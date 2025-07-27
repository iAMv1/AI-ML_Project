"""
ESM2 with QLoRA Implementation for 8GB VRAM
Ultra-memory-efficient protein language model fine-tuning.
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModel, 
    AutoTokenizer, 
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training,
    TaskType
)
import logging
from typing import Dict, Optional, Tuple
import os


class ESM2QLoRAModel(nn.Module):
    """ESM2 model with QLoRA for drug-target affinity prediction."""
    
    def __init__(self, config: Dict):
        """Initialize ESM2 QLoRA model.
        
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
        self._setup_quantization_config()
        self._load_model_and_tokenizer()
        self._setup_lora()
        self._setup_prediction_head()
        
        self.logger.info(f"ESM2 QLoRA model initialized with {self.get_num_parameters():,} parameters")
    
    def _setup_quantization_config(self):
        """Setup 4-bit quantization configuration for maximum memory savings."""
        quant_config = self.config.get('quantization', {})
        
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=quant_config.get('load_in_4bit', True),
            bnb_4bit_quant_type=quant_config.get('bnb_4bit_quant_type', 'nf4'),
            bnb_4bit_compute_dtype=getattr(torch, quant_config.get('bnb_4bit_compute_dtype', 'float16')),
            bnb_4bit_use_double_quant=quant_config.get('bnb_4bit_use_double_quant', True),
        )
        
        self.logger.info("4-bit quantization configured for maximum memory efficiency")
    
    def _load_model_and_tokenizer(self):
        """Load ESM2 model and tokenizer with quantization."""
        self.logger.info(f"Loading {self.model_name} with 4-bit quantization...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Load model with quantization
        self.esm2_model = AutoModel.from_pretrained(
            self.model_name,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        # Enable gradient checkpointing for memory efficiency
        self.esm2_model.gradient_checkpointing_enable()
        
        # Prepare for k-bit training
        self.esm2_model = prepare_model_for_kbit_training(self.esm2_model)
        
        self.logger.info("ESM2 model loaded with quantization")
    
    def _setup_lora(self):
        """Setup LoRA adapters."""
        lora_config_dict = self.config.get('lora', {})
        
        self.lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_config_dict.get('r', 8),
            lora_alpha=lora_config_dict.get('lora_alpha', 16),
            target_modules=lora_config_dict.get('target_modules', ["query", "value"]),
            lora_dropout=lora_config_dict.get('lora_dropout', 0.1),
            bias=lora_config_dict.get('bias', "none"),
        )
        
        # Apply LoRA to the model
        self.esm2_model = get_peft_model(self.esm2_model, self.lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.esm2_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.esm2_model.parameters())
        
        self.logger.info(f"LoRA applied: {trainable_params:,} trainable params "
                        f"({trainable_params/total_params*100:.2f}% of total)")
    
    def _setup_prediction_head(self):
        """Setup prediction head for affinity prediction."""
        # Get the hidden size from ESM2 model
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
        
        self.logger.info(f"Prediction head initialized: {hidden_size} -> {self.output_dim}")
    
    def encode_protein(self, sequences: list, max_length: int = 1000) -> torch.Tensor:
        """Encode protein sequences using ESM2.
        
        Args:
            sequences: List of protein sequences
            max_length: Maximum sequence length
            
        Returns:
            Protein embeddings tensor
        """
        # Tokenize sequences
        inputs = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
        # Move to device
        device = next(self.esm2_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Forward pass through ESM2
        with torch.no_grad():
            outputs = self.esm2_model(**inputs)
        
        # Use CLS token embedding (first token)
        protein_embeddings = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        return protein_embeddings
    
    def forward(self, protein_sequences: list) -> torch.Tensor:
        """Forward pass for affinity prediction.
        
        Args:
            protein_sequences: List of protein sequences
            
        Returns:
            Predicted affinities
        """
        # Encode proteins
        protein_embeddings = self.encode_protein(protein_sequences)
        
        # Predict affinity
        affinity_pred = self.prediction_head(protein_embeddings)
        
        return affinity_pred
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save_model(self, save_directory: str):
        """Save the model and tokenizer.
        
        Args:
            save_directory: Directory to save the model
        """
        os.makedirs(save_directory, exist_ok=True)
        
        # Save LoRA adapters
        self.esm2_model.save_pretrained(save_directory)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_directory)
        
        # Save prediction head
        torch.save(self.prediction_head.state_dict(), 
                  os.path.join(save_directory, 'prediction_head.pt'))
        
        # Save config
        import json
        with open(os.path.join(save_directory, 'model_config.json'), 'w') as f:
            json.dump(self.config, f, indent=2)
        
        self.logger.info(f"Model saved to {save_directory}")
    
    @classmethod
    def load_model(cls, load_directory: str, config: Optional[Dict] = None):
        """Load a saved model.
        
        Args:
            load_directory: Directory containing saved model
            config: Optional config override
            
        Returns:
            Loaded model instance
        """
        # Load config if not provided
        if config is None:
            import json
            config_path = os.path.join(load_directory, 'model_config.json')
            with open(config_path, 'r') as f:
                config = json.load(f)
        
        # Create model instance
        model = cls(config)
        
        # Load LoRA adapters
        model.esm2_model = model.esm2_model.from_pretrained(load_directory)
        
        # Load prediction head
        head_path = os.path.join(load_directory, 'prediction_head.pt')
        model.prediction_head.load_state_dict(torch.load(head_path))
        
        return model
    
    def print_memory_usage(self):
        """Print current GPU memory usage."""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
            
            self.logger.info(f"GPU Memory - Allocated: {memory_allocated:.2f} GB, "
                           f"Reserved: {memory_reserved:.2f} GB")


class ESM2QLoRATrainer:
    """Trainer class for ESM2 QLoRA model."""
    
    def __init__(self, model: ESM2QLoRAModel, config: Dict):
        """Initialize trainer.
        
        Args:
            model: ESM2 QLoRA model instance
            config: Training configuration
        """
        self.model = model
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Setup training parameters
        self.learning_rate = config.get('learning_rate', 2e-4)
        self.weight_decay = config.get('weight_decay', 0.01)
        self.warmup_steps = config.get('warmup_steps', 100)
        self.max_epochs = config.get('max_epochs', 3)
        
    def setup_optimizer(self):
        """Setup optimizer for training trainable parameters only."""
        # Only optimize trainable parameters (LoRA + prediction head)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            eps=1e-8
        )
        
        self.logger.info(f"Optimizer setup for {len(trainable_params)} parameter groups")
    
    def train_step(self, batch: Dict) -> float:
        """Single training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Training loss
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        predictions = self.model(batch['protein_sequences'])
        
        # Calculate loss
        targets = batch['affinities'].unsqueeze(1)  # [batch_size, 1]
        loss = nn.MSELoss()(predictions, targets)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        # Optimizer step
        self.optimizer.step()
        
        return loss.item()


def create_esm2_qlora_model(config: Dict) -> ESM2QLoRAModel:
    """Factory function to create ESM2 QLoRA model.
    
    Args:
        config: Model configuration
        
    Returns:
        ESM2 QLoRA model instance
    """
    return ESM2QLoRAModel(config)


# Example usage
if __name__ == "__main__":
    # Example configuration
    config = {
        'model_name': 'facebook/esm2_t6_8M_UR50D',
        'quantization': {
            'load_in_4bit': True,
            'bnb_4bit_quant_type': 'nf4',
            'bnb_4bit_compute_dtype': 'float16',
            'bnb_4bit_use_double_quant': True,
        },
        'lora': {
            'r': 8,
            'lora_alpha': 16,
            'target_modules': ['query', 'value'],
            'lora_dropout': 0.1,
            'bias': 'none',
        },
        'hidden_dim': 320,
        'output_dim': 1
    }
    
    # Create model
    model = create_esm2_qlora_model(config)
    
    # Print model info
    print(f"Total parameters: {model.get_num_parameters():,}")
    print(f"Trainable parameters: {model.get_trainable_parameters():,}")
    
    # Test forward pass
    test_sequences = ["MKLLVVVGGGGLLAA", "MKLLLVAAGGGGAAA"]
    with torch.no_grad():
        output = model(test_sequences)
        print(f"Output shape: {output.shape}")
    
    # Print memory usage
    model.print_memory_usage()
