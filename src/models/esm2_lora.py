"""
ESM2 with LoRA Implementation for 8GB VRAM
Memory-efficient protein language model with LoRA adapters.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import logging
from typing import Dict, Optional, List
import os


class ESM2LoRAModel(nn.Module):
    """ESM2 model with LoRA for drug-target affinity prediction."""
    
    def __init__(self, config: Dict):
        """Initialize ESM2 LoRA model.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__()
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Model parameters
        self.model_name = config.get('model_name', 'facebook/esm2_t6_8M_UR50D')
        self.hidden_dim = config.get('hidden_dim', 320)
        self.output_dim = config.get('output_dim', 1)
        
        # Initialize components
        self._load_model_and_tokenizer()
        self._setup_lora()
        self._setup_prediction_head()
        
        self.logger.info(f"ESM2 LoRA model initialized with {self.get_num_parameters():,} parameters")
    
    def _load_model_and_tokenizer(self):
        """Load ESM2 model and tokenizer."""
        self.logger.info("Loading ESM2 model and tokenizer...")
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Load model in fp16 for memory efficiency
        self.esm2_model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Enable gradient checkpointing
        self.esm2_model.gradient_checkpointing_enable()
        
        self.logger.info("ESM2 model and tokenizer loaded")
    
    def _setup_lora(self):
        """Setup LoRA adapters."""
        self.lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=self.config.get('r', 8),
            lora_alpha=self.config.get('lora_alpha', 16),
            target_modules=self.config.get('target_modules', ["query", "value"]),
            lora_dropout=self.config.get('lora_dropout', 0.1),
            bias=self.config.get('bias', "none"),
        )
        
        # Apply LoRA to the model
        self.esm2_model = get_peft_model(self.esm2_model, self.lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.esm2_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.esm2_model.parameters())
        
        self.logger.info(f"LoRA applied: {trainable_params:,} trainable params "
                        f"({trainable_params/total_params*100:.2f}%% of total)")
    
    def _setup_prediction_head(self):
        """Setup prediction head for affinity prediction."""
        hidden_size = self.esm2_model.config.hidden_size
        
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_size, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, self.output_dim)
        )
        
        self.logger.info(f"Prediction head: {hidden_size} -> {self.output_dim}")
    
    def encode_protein(self, sequences: List[str], max_length: int = 1000) -> torch.Tensor:
        """Encode protein sequences.
        
        Args:
            sequences: List of protein sequences
            max_length: Maximum sequence length
            
        Returns:
            Protein embeddings
        """
        inputs = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
        device = next(self.esm2_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = self.esm2_model(**inputs)
        protein_embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
        
        return protein_embeddings
    
    def forward(self, protein_sequences: List[str]) -> torch.Tensor:
        """Forward pass.
        
        Args:
            protein_sequences: List of protein sequences
            
        Returns:
            Predicted affinities
        """
        protein_embeddings = self.encode_protein(protein_sequences)
        affinity_pred = self.prediction_head(protein_embeddings)
        return affinity_pred
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save_model(self, save_directory: str):
        """Save model."""
        os.makedirs(save_directory, exist_ok=True)
        self.esm2_model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        torch.save(self.prediction_head.state_dict(), 
                  os.path.join(save_directory, 'prediction_head.pt'))
        
        import json
        with open(os.path.join(save_directory, 'model_config.json'), 'w') as f:
            json.dump(self.config, f, indent=2)
