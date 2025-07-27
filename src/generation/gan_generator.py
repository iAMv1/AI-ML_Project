"""
Molecular GAN for Drug Generation
Generative Adversarial Network for molecular generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class MolecularGenerator(nn.Module):
    """Generator network for molecular GAN."""
    
    def __init__(self, config: Dict):
        """Initialize generator.
        
        Args:
            config: Generator configuration
        """
        super().__init__()
        
        self.input_dim = config.get('input_dim', 100)
        self.hidden_dims = config.get('hidden_dims', [256, 512, 256])
        self.output_dim = config.get('output_dim', 120)
        
        # Build network
        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(True),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Final layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        layers.append(nn.Tanh())  # Output in [-1, 1]
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Generate molecular representation from noise.
        
        Args:
            noise: Random noise [batch_size, input_dim]
            
        Returns:
            Generated molecular representation [batch_size, output_dim]
        """
        return self.network(noise)


class MolecularDiscriminator(nn.Module):
    """Discriminator network for molecular GAN."""
    
    def __init__(self, config: Dict):
        """Initialize discriminator.
        
        Args:
            config: Discriminator configuration
        """
        super().__init__()
        
        self.input_dim = config.get('input_dim', 120)
        self.hidden_dims = config.get('hidden_dims', [256, 512, 256])
        self.output_dim = config.get('output_dim', 1)
        
        # Build network
        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LeakyReLU(0.2, True),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Final layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Discriminate between real and fake molecules.
        
        Args:
            x: Molecular representation [batch_size, input_dim]
            
        Returns:
            Probability of being real [batch_size, 1]
        """
        return self.network(x)


class MolecularGAN(nn.Module):
    """Complete GAN for molecular generation."""
    
    def __init__(self, config: Dict):
        """Initialize molecular GAN.
        
        Args:
            config: GAN configuration
        """
        super().__init__()
        self.config = config
        
        # Initialize networks
        self.generator = MolecularGenerator(config.get('generator', {}))
        self.discriminator = MolecularDiscriminator(config.get('discriminator', {}))
        
        # Molecular representation parameters
        self.vocab_size = 65
        self.max_length = 120
        
        # Character vocabulary (same as VAE)
        self.chars = ['pad', 'start', 'end', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I',
                     '(', ')', '[', ']', '=', '#', '@', '+', '-', '1', '2', '3', '4', '5', '6',
                     'c', 'n', 'o', 's', 'p', 'H', '\\', '/', '%', '7', '8', '9']
        
        while len(self.chars) < self.vocab_size:
            self.chars.append(f'unk_{len(self.chars)}')
        
        self.char_to_idx = {char: idx for idx, char in enumerate(self.chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        # Convert continuous output to discrete tokens
        self.output_to_tokens = nn.Sequential(
            nn.Linear(self.generator.output_dim, self.max_length * self.vocab_size),
            nn.Softmax(dim=-1)
        )
    
    def generate_molecules(self, num_samples: int, temperature: float = 1.0) -> torch.Tensor:
        """Generate molecules using the generator.
        
        Args:
            num_samples: Number of molecules to generate
            temperature: Sampling temperature
            
        Returns:
            Generated molecular representations
        """
        device = next(self.generator.parameters()).device
        
        # Sample noise
        noise = torch.randn(num_samples, self.generator.input_dim, device=device) * temperature
        
        # Generate
        with torch.no_grad():
            generated = self.generator(noise)
            
            # Convert to token probabilities
            token_probs = self.output_to_tokens(generated)
            token_probs = token_probs.view(num_samples, self.max_length, self.vocab_size)
            
            # Sample tokens
            tokens = torch.multinomial(token_probs.view(-1, self.vocab_size), 1)
            tokens = tokens.view(num_samples, self.max_length)
        
        return tokens
    
    def smiles_to_tensor(self, smiles_list: List[str]) -> torch.Tensor:
        """Convert SMILES to tensor representation.
        
        Args:
            smiles_list: List of SMILES strings
            
        Returns:
            Tensor representation
        """
        batch_size = len(smiles_list)
        tensor = torch.zeros(batch_size, self.max_length, dtype=torch.long)
        
        for i, smiles in enumerate(smiles_list):
            sequence = ['start'] + list(smiles) + ['end']
            
            indices = []
            for char in sequence:
                indices.append(self.char_to_idx.get(char, 0))
            
            if len(indices) > self.max_length:
                indices = indices[:self.max_length]
            else:
                indices.extend([0] * (self.max_length - len(indices)))
            
            tensor[i] = torch.tensor(indices)
        
        return tensor
    
    def tensor_to_smiles(self, tensor: torch.Tensor) -> List[str]:
        """Convert tensor to SMILES strings.
        
        Args:
            tensor: Tensor representation
            
        Returns:
            List of SMILES strings
        """
        smiles_list = []
        
        for i in range(tensor.size(0)):
            chars = []
            for idx in tensor[i]:
                char = self.idx_to_char.get(idx.item(), '')
                
                if char in ['end', 'pad']:
                    break
                elif char == 'start':
                    continue
                else:
                    chars.append(char)
            
            smiles = ''.join(chars)
            smiles_list.append(smiles)
        
        return smiles_list
    
    def compute_generator_loss(self, fake_output: torch.Tensor) -> torch.Tensor:
        """Compute generator loss.
        
        Args:
            fake_output: Discriminator output for fake samples
            
        Returns:
            Generator loss
        """
        # Generator wants discriminator to output 1 for fake samples
        target = torch.ones_like(fake_output)
        return F.binary_cross_entropy(fake_output, target)
    
    def compute_discriminator_loss(self, real_output: torch.Tensor, 
                                  fake_output: torch.Tensor) -> torch.Tensor:
        """Compute discriminator loss.
        
        Args:
            real_output: Discriminator output for real samples
            fake_output: Discriminator output for fake samples
            
        Returns:
            Discriminator loss
        """
        # Real samples should output 1
        real_loss = F.binary_cross_entropy(real_output, torch.ones_like(real_output))
        
        # Fake samples should output 0
        fake_loss = F.binary_cross_entropy(fake_output, torch.zeros_like(fake_output))
        
        return (real_loss + fake_loss) / 2


class WassersteinMolecularGAN(MolecularGAN):
    """Wasserstein GAN variant for more stable training."""
    
    def __init__(self, config: Dict):
        """Initialize Wasserstein GAN."""
        super().__init__(config)
        
        # Remove sigmoid from discriminator (critic)
        # Replace with linear output
        discriminator_layers = list(self.discriminator.network.children())[:-1]  # Remove sigmoid
        discriminator_layers.append(nn.Linear(
            self.discriminator.network[-2].in_features, 1
        ))
        self.discriminator.network = nn.Sequential(*discriminator_layers)
    
    def compute_generator_loss(self, fake_output: torch.Tensor) -> torch.Tensor:
        """Compute Wasserstein generator loss."""
        return -torch.mean(fake_output)
    
    def compute_discriminator_loss(self, real_output: torch.Tensor, 
                                  fake_output: torch.Tensor) -> torch.Tensor:
        """Compute Wasserstein discriminator loss."""
        return torch.mean(fake_output) - torch.mean(real_output)
    
    def gradient_penalty(self, real_samples: torch.Tensor, 
                        fake_samples: torch.Tensor, lambda_gp: float = 10.0) -> torch.Tensor:
        """Compute gradient penalty for WGAN-GP.
        
        Args:
            real_samples: Real samples
            fake_samples: Generated samples
            lambda_gp: Gradient penalty weight
            
        Returns:
            Gradient penalty
        """
        batch_size = real_samples.size(0)
        device = real_samples.device
        
        # Random interpolation
        alpha = torch.rand(batch_size, 1, device=device)
        interpolated = alpha * real_samples + (1 - alpha) * fake_samples
        interpolated.requires_grad_(True)
        
        # Compute discriminator output
        disc_interpolated = self.discriminator(interpolated)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=disc_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(disc_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Gradient penalty
        gradients_norm = gradients.norm(2, dim=1)
        gradient_penalty = lambda_gp * ((gradients_norm - 1) ** 2).mean()
        
        return gradient_penalty
