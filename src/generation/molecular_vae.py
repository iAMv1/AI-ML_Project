"""
Molecular VAE for Drug Generation
Variational Autoencoder for SMILES string generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np


class MolecularVAE(nn.Module):
    """Variational Autoencoder for molecular generation."""
    
    def __init__(self, config: Dict):
        """Initialize Molecular VAE.
        
        Args:
            config: VAE configuration
        """
        super().__init__()
        self.config = config
        
        # Model parameters
        self.input_dim = config.get('input_dim', 120)
        self.hidden_dim = config.get('hidden_dim', 256)
        self.latent_dim = config.get('latent_dim', 56)
        self.max_length = config.get('max_length', 120)
        self.vocab_size = config.get('vocab_size', 65)
        
        # Character vocabulary for SMILES
        self.chars = ['pad', 'start', 'end', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I',
                     '(', ')', '[', ']', '=', '#', '@', '+', '-', '1', '2', '3', '4', '5', '6',
                     'c', 'n', 'o', 's', 'p', 'H', '\\', '/', '%', '7', '8', '9']
        
        # Extend vocabulary to vocab_size
        while len(self.chars) < self.vocab_size:
            self.chars.append(f'unk_{len(self.chars)}')
        
        self.char_to_idx = {char: idx for idx, char in enumerate(self.chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        # Build model
        self._build_encoder()
        self._build_decoder()
    
    def _build_encoder(self):
        """Build the encoder network."""
        # Embedding layer
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_dim)
        
        # Bidirectional LSTM encoder
        self.encoder_lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        
        # Latent space projections
        self.fc_mu = nn.Linear(self.hidden_dim * 2, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim * 2, self.latent_dim)
    
    def _build_decoder(self):
        """Build the decoder network."""
        # Latent to hidden projection
        self.latent_to_hidden = nn.Linear(self.latent_dim, self.hidden_dim)
        
        # LSTM decoder
        self.decoder_lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
        # Output projection
        self.output_projection = nn.Linear(self.hidden_dim, self.vocab_size)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent space.
        
        Args:
            x: Input sequences [batch_size, seq_len]
            
        Returns:
            Tuple of (mu, logvar)
        """
        # Embed input
        embedded = self.embedding(x)  # [batch_size, seq_len, hidden_dim]
        
        # LSTM encoding
        lstm_out, (hidden, _) = self.encoder_lstm(embedded)
        
        # Use final hidden state (concatenate both directions)
        if self.encoder_lstm.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)  # [batch_size, hidden_dim*2]
        else:
            hidden = hidden[-1]  # [batch_size, hidden_dim]
        
        # Project to latent space
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling.
        
        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            
        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
        """Decode latent vector to sequence.
        
        Args:
            z: Latent vector [batch_size, latent_dim]
            max_length: Maximum sequence length
            
        Returns:
            Decoded sequences [batch_size, max_length, vocab_size]
        """
        batch_size = z.size(0)
        max_length = max_length or self.max_length
        
        # Initialize decoder
        hidden = self.latent_to_hidden(z).unsqueeze(0)  # [1, batch_size, hidden_dim]
        cell = torch.zeros_like(hidden)
        
        # Initialize with start token
        input_token = torch.full((batch_size, 1), self.char_to_idx['start'], 
                                device=z.device, dtype=torch.long)
        
        outputs = []
        
        for _ in range(max_length):
            # Embed current input
            embedded = self.embedding(input_token)  # [batch_size, 1, hidden_dim]
            
            # LSTM step
            lstm_out, (hidden, cell) = self.decoder_lstm(embedded, (hidden, cell))
            
            # Project to vocabulary
            output = self.output_projection(lstm_out)  # [batch_size, 1, vocab_size]
            outputs.append(output)
            
            # Next input (teacher forcing during training, sampling during inference)
            if self.training:
                # During training, we would use teacher forcing
                # For now, use sampling
                probs = F.softmax(output.squeeze(1), dim=-1)
                input_token = torch.multinomial(probs, 1)
            else:
                # During inference, use sampling
                probs = F.softmax(output.squeeze(1), dim=-1)
                input_token = torch.multinomial(probs, 1)
        
        return torch.cat(outputs, dim=1)  # [batch_size, max_length, vocab_size]
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input sequences [batch_size, seq_len]
            
        Returns:
            Tuple of (reconstructed, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        
        return reconstructed, mu, logvar
    
    def sample(self, num_samples: int, temperature: float = 1.0) -> torch.Tensor:
        """Sample new molecules from the latent space.
        
        Args:
            num_samples: Number of samples to generate
            temperature: Sampling temperature
            
        Returns:
            Generated sequences
        """
        device = next(self.parameters()).device
        
        # Sample from latent space
        z = torch.randn(num_samples, self.latent_dim, device=device) * temperature
        
        # Decode
        with torch.no_grad():
            generated = self.decode(z)
        
        return generated
    
    def smiles_to_tensor(self, smiles_list: List[str]) -> torch.Tensor:
        """Convert SMILES strings to tensor representation.
        
        Args:
            smiles_list: List of SMILES strings
            
        Returns:
            Tensor representation [batch_size, max_length]
        """
        batch_size = len(smiles_list)
        tensor = torch.zeros(batch_size, self.max_length, dtype=torch.long)
        
        for i, smiles in enumerate(smiles_list):
            # Add start token
            sequence = ['start'] + list(smiles) + ['end']
            
            # Convert to indices
            indices = []
            for char in sequence:
                if char in self.char_to_idx:
                    indices.append(self.char_to_idx[char])
                else:
                    indices.append(self.char_to_idx.get('unk_0', 0))  # Unknown token
            
            # Pad or truncate
            if len(indices) > self.max_length:
                indices = indices[:self.max_length]
            else:
                indices.extend([self.char_to_idx['pad']] * (self.max_length - len(indices)))
            
            tensor[i] = torch.tensor(indices)
        
        return tensor
    
    def tensor_to_smiles(self, tensor: torch.Tensor) -> List[str]:
        """Convert tensor representation to SMILES strings.
        
        Args:
            tensor: Tensor representation [batch_size, max_length, vocab_size] or [batch_size, max_length]
            
        Returns:
            List of SMILES strings
        """
        if len(tensor.shape) == 3:
            # Convert from logits to indices
            indices = torch.argmax(tensor, dim=-1)
        else:
            indices = tensor
        
        smiles_list = []
        
        for i in range(indices.size(0)):
            chars = []
            for idx in indices[i]:
                char = self.idx_to_char.get(idx.item(), '')
                
                # Stop at end token or padding
                if char in ['end', 'pad']:
                    break
                elif char == 'start':
                    continue
                else:
                    chars.append(char)
            
            smiles = ''.join(chars)
            smiles_list.append(smiles)
        
        return smiles_list
    
    def compute_loss(self, x: torch.Tensor, reconstructed: torch.Tensor, 
                    mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        """Compute VAE loss.
        
        Args:
            x: Original input
            reconstructed: Reconstructed output
            mu: Latent mean
            logvar: Latent log variance
            beta: KL divergence weight
            
        Returns:
            Total loss
        """
        # Reconstruction loss
        recon_loss = F.cross_entropy(
            reconstructed.reshape(-1, self.vocab_size),
            x.reshape(-1),
            ignore_index=self.char_to_idx['pad']
        )
        
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss /= x.size(0) * x.size(1)  # Normalize by batch size and sequence length
        
        # Total loss
        total_loss = recon_loss + beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
