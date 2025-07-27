"""
Ensemble Model Implementation for Enhanced DTA Project
Memory-efficient ensemble combining ESM2-LoRA, ESM2-QLoRA, and DoubleSG-Enhanced.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
import logging
import os
from .esm2_lora import ESM2LoRAModel
from .esm2_qlora import ESM2QLoRAModel
from .doublesg_enhanced import DoubleSGEnhanced


class MemoryEfficientEnsemble(nn.Module):
    """Memory-efficient ensemble for 8GB VRAM constraint."""
    
    def __init__(self, models: Dict[str, nn.Module], config: Dict):
        """Initialize ensemble.
        
        Args:
            models: Dictionary of model name -> model instance
            config: Ensemble configuration
        """
        super().__init__()
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Store models
        self.models = nn.ModuleDict(models)
        self.model_names = list(models.keys())
        
        # Ensemble parameters
        self.voting_type = config.get('voting_type', 'soft')
        self.weights = config.get('weights', None)
        self.temperature = config.get('temperature', 1.0)
        self.max_memory_gb = config.get('max_memory_gb', 6)  # Leave 2GB buffer
        
        # Initialize weights if not provided
        if self.weights is None:
            self.weights = [1.0 / len(self.models) for _ in self.models]
        
        self.weights = torch.tensor(self.weights, dtype=torch.float32)
        
        # Memory management
        self.current_loaded_model = None
        
        self.logger.info(f"Ensemble initialized with {len(self.models)} models")
        self.logger.info(f"Voting type: {self.voting_type}, Weights: {self.weights.tolist()}")
    
    def _get_memory_usage_gb(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0
    
    def _load_model_on_demand(self, model_name: str):
        """Load specific model to GPU and unload others."""
        if self.current_loaded_model == model_name:
            return  # Already loaded
        
        # Unload current model
        if self.current_loaded_model is not None:
            self.models[self.current_loaded_model].cpu()
            torch.cuda.empty_cache()
        
        # Load target model
        self.models[model_name].cuda()
        self.current_loaded_model = model_name
        
        memory_usage = self._get_memory_usage_gb()
        self.logger.debug(f"Loaded {model_name}, Memory usage: {memory_usage:.2f} GB")
    
    def _predict_single_model(self, model_name: str, drug_data, protein_data) -> torch.Tensor:
        """Get prediction from a single model.
        
        Args:
            model_name: Name of the model
            drug_data: Drug input data
            protein_data: Protein input data
            
        Returns:
            Model predictions
        """
        self._load_model_on_demand(model_name)
        model = self.models[model_name]
        
        model.eval()
        with torch.no_grad():
            if 'esm2' in model_name.lower():
                # ESM2 models only need protein sequences
                predictions = model(protein_data)
            else:
                # DoubleSG model needs both drug and protein data
                predictions = model(drug_data, protein_data)
        
        # Move predictions to CPU to save GPU memory
        return predictions.cpu()
    
    def predict_ensemble(self, drug_data, protein_data, return_individual: bool = False) -> Union[torch.Tensor, Dict]:
        """Make ensemble predictions.
        
        Args:
            drug_data: Drug input data
            protein_data: Protein input data
            return_individual: Whether to return individual model predictions
            
        Returns:
            Ensemble prediction or dict with individual and ensemble predictions
        """
        individual_predictions = {}
        
        # Get predictions from each model
        for i, model_name in enumerate(self.model_names):
            pred = self._predict_single_model(model_name, drug_data, protein_data)
            individual_predictions[model_name] = pred
        
        # Combine predictions
        predictions_list = [individual_predictions[name] for name in self.model_names]
        predictions_tensor = torch.stack(predictions_list, dim=0)  # [num_models, batch_size, 1]
        
        if self.voting_type == 'soft':
            # Weighted average
            weights = self.weights.view(-1, 1, 1)  # [num_models, 1, 1]
            ensemble_pred = torch.sum(predictions_tensor * weights, dim=0)
        else:
            # Hard voting (simple average)
            ensemble_pred = torch.mean(predictions_tensor, dim=0)
        
        # Apply temperature scaling if specified
        if self.temperature != 1.0:
            ensemble_pred = ensemble_pred / self.temperature
        
        if return_individual:
            return {
                'ensemble': ensemble_pred,
                'individual': individual_predictions
            }
        else:
            return ensemble_pred
    
    def forward(self, drug_data, protein_data):
        """Forward pass for training."""
        return self.predict_ensemble(drug_data, protein_data)
    
    def train_ensemble(self, train_loader, val_loader, config: Dict):
        """Train the ensemble using stacking approach.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
        """
        self.logger.info("Starting ensemble training...")
        
        # Meta-learner for stacking
        meta_learner = nn.Sequential(
            nn.Linear(len(self.models), 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        ).cuda()
        
        optimizer = torch.optim.AdamW(meta_learner.parameters(), lr=1e-4)
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(config.get('max_epochs', 10)):
            # Training phase
            meta_learner.train()
            train_losses = []
            
            for batch in train_loader:
                drug_data = batch['drug_data']
                protein_data = batch['protein_sequences']
                targets = batch['affinities']
                
                # Get base model predictions
                base_predictions = []
                for model_name in self.model_names:
                    pred = self._predict_single_model(model_name, drug_data, protein_data)
                    base_predictions.append(pred)
                
                # Stack predictions
                stacked_pred = torch.cat(base_predictions, dim=1).cuda()  # [batch_size, num_models]
                
                # Meta-learner prediction
                meta_pred = meta_learner(stacked_pred)
                
                # Compute loss
                loss = criterion(meta_pred, targets.cuda().unsqueeze(1))
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
            
            # Validation phase
            meta_learner.eval()
            val_losses = []
            
            with torch.no_grad():
                for batch in val_loader:
                    drug_data = batch['drug_data']
                    protein_data = batch['protein_sequences']
                    targets = batch['affinities']
                    
                    # Get base model predictions
                    base_predictions = []
                    for model_name in self.model_names:
                        pred = self._predict_single_model(model_name, drug_data, protein_data)
                        base_predictions.append(pred)
                    
                    stacked_pred = torch.cat(base_predictions, dim=1).cuda()
                    meta_pred = meta_learner(stacked_pred)
                    loss = criterion(meta_pred, targets.cuda().unsqueeze(1))
                    val_losses.append(loss.item())
            
            # Logging
            avg_train_loss = sum(train_losses) / len(train_losses)
            avg_val_loss = sum(val_losses) / len(val_losses)
            
            self.logger.info(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, "
                           f"Val Loss = {avg_val_loss:.4f}")
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best meta-learner
                torch.save(meta_learner.state_dict(), 'best_meta_learner.pt')
            else:
                patience_counter += 1
                if patience_counter >= config.get('patience', 5):
                    self.logger.info("Early stopping triggered")
                    break
        
        # Load best meta-learner
        meta_learner.load_state_dict(torch.load('best_meta_learner.pt'))
        self.meta_learner = meta_learner
        
        self.logger.info("Ensemble training completed")
    
    def save_ensemble(self, save_directory: str):
        """Save the entire ensemble.
        
        Args:
            save_directory: Directory to save ensemble
        """
        os.makedirs(save_directory, exist_ok=True)
        
        # Save individual models
        for model_name, model in self.models.items():
            model_dir = os.path.join(save_directory, model_name)
            os.makedirs(model_dir, exist_ok=True)
            
            if hasattr(model, 'save_model'):
                model.save_model(model_dir)
            else:
                torch.save(model.state_dict(), os.path.join(model_dir, 'model.pt'))
        
        # Save ensemble config
        import json
        config_path = os.path.join(save_directory, 'ensemble_config.json')
        with open(config_path, 'w') as f:
            json.dump({
                'model_names': self.model_names,
                'weights': self.weights.tolist(),
                'voting_type': self.voting_type,
                'temperature': self.temperature
            }, f, indent=2)
        
        # Save meta-learner if exists
        if hasattr(self, 'meta_learner'):
            torch.save(self.meta_learner.state_dict(), 
                      os.path.join(save_directory, 'meta_learner.pt'))
        
        self.logger.info(f"Ensemble saved to {save_directory}")
    
    def load_ensemble(self, load_directory: str):
        """Load the entire ensemble.
        
        Args:
            load_directory: Directory containing saved ensemble
        """
        # Load ensemble config
        import json
        config_path = os.path.join(load_directory, 'ensemble_config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.weights = torch.tensor(config['weights'])
        self.voting_type = config['voting_type']
        self.temperature = config['temperature']
        
        # Load individual models
        for model_name in config['model_names']:
            model_dir = os.path.join(load_directory, model_name)
            
            if hasattr(self.models[model_name], 'load_model'):
                self.models[model_name].load_model(model_dir)
            else:
                state_dict = torch.load(os.path.join(model_dir, 'model.pt'))
                self.models[model_name].load_state_dict(state_dict)
        
        # Load meta-learner if exists
        meta_learner_path = os.path.join(load_directory, 'meta_learner.pt')
        if os.path.exists(meta_learner_path):
            self.meta_learner = nn.Sequential(
                nn.Linear(len(self.models), 32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 16), 
                nn.ReLU(),
                nn.Linear(16, 1)
            )
            self.meta_learner.load_state_dict(torch.load(meta_learner_path))
        
        self.logger.info(f"Ensemble loaded from {load_directory}")
    
    def get_model_predictions_analysis(self, data_loader) -> Dict:
        """Analyze individual model predictions for ensemble analysis.
        
        Args:
            data_loader: Data loader for analysis
            
        Returns:
            Dictionary with prediction analysis
        """
        all_predictions = {name: [] for name in self.model_names}
        all_targets = []
        
        for batch in data_loader:
            drug_data = batch['drug_data']
            protein_data = batch['protein_sequences']
            targets = batch['affinities']
            
            # Get predictions from each model
            for model_name in self.model_names:
                pred = self._predict_single_model(model_name, drug_data, protein_data)
                all_predictions[model_name].append(pred)
            
            all_targets.append(targets)
        
        # Concatenate all predictions
        for model_name in self.model_names:
            all_predictions[model_name] = torch.cat(all_predictions[model_name], dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Calculate correlations and errors
        analysis = {'targets': all_targets.numpy()}
        
        for model_name in self.model_names:
            preds = all_predictions[model_name].numpy()
            analysis[model_name] = {
                'predictions': preds,
                'mse': torch.nn.functional.mse_loss(
                    torch.tensor(preds), all_targets).item(),
                'correlation': torch.corrcoef(torch.stack([
                    torch.tensor(preds).flatten(), all_targets.flatten()
                ]))[0, 1].item()
            }
        
        return analysis


def create_ensemble(model_configs: Dict, ensemble_config: Dict) -> MemoryEfficientEnsemble:
    """Factory function to create ensemble.
    
    Args:
        model_configs: Configuration for each model
        ensemble_config: Ensemble configuration
        
    Returns:
        Ensemble instance
    """
    models = {}
    
    # Create individual models
    for model_name, config in model_configs.items():
        if 'esm2_lora' in model_name:
            models[model_name] = ESM2LoRAModel(config)
        elif 'esm2_qlora' in model_name:
            models[model_name] = ESM2QLoRAModel(config)
        elif 'doublesg' in model_name:
            models[model_name] = DoubleSGEnhanced(config)
        else:
            raise ValueError(f"Unknown model type: {model_name}")
    
    return MemoryEfficientEnsemble(models, ensemble_config)


# Example usage
if __name__ == "__main__":
    # Example model configurations
    model_configs = {
        'esm2_lora': {'model_name': 'facebook/esm2_t6_8M_UR50D', 'hidden_dim': 320},
        'esm2_qlora': {'model_name': 'facebook/esm2_t6_8M_UR50D', 'hidden_dim': 320},
        'doublesg_enhanced': {'hidden_dim': 128}
    }
    
    ensemble_config = {
        'voting_type': 'soft',
        'weights': [0.33, 0.33, 0.34],
        'temperature': 1.0
    }
    
    ensemble = create_ensemble(model_configs, ensemble_config)
    print(f"Ensemble created with {len(ensemble.models)} models")
