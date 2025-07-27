# Run predictions
#!/usr/bin/env python3
"""
Inference Script for Enhanced DTA Project
Run predictions on new drug-target pairs using trained models.
"""

import os
import sys
import argparse
import logging
import time
import json
import csv
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Tuple, Dict, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from inference.predictor import DTAPredictor
from inference.ensemble_predictor import EnsembleDTAPredictor
from utils.logging_utils import setup_logger, log_memory_usage
from utils.molecular import MolecularProcessor, validate_drug_molecule
from utils.protein import ProteinProcessor, validate_protein_sequence
from utils.visualization import plot_molecular_structure


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference on drug-target pairs using trained models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model selection (mutually exclusive)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument('--model-path', type=str,
                           help='Path to single trained model')
    model_group.add_argument('--ensemble-config', type=str,
                           help='Path to ensemble configuration file')
    model_group.add_argument('--ensemble-models', nargs='+',
                           help='Paths to multiple models for ensemble')
    
    # Input data (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input-file', type=str,
                           help='CSV file with SMILES and protein sequences')
    input_group.add_argument('--smiles', type=str,
                           help='Single SMILES string')
    input_group.add_argument('--interactive', action='store_true',
                           help='Interactive mode for single predictions')
    
    # Additional input parameters (for single prediction)
    parser.add_argument('--protein-sequence', type=str,
                       help='Protein sequence (required with --smiles)')
    parser.add_argument('--compound-name', type=str,
                       help='Name/ID for the compound')
    parser.add_argument('--target-name', type=str,
                       help='Name/ID for the target protein')
    
    # Input file parameters
    parser.add_argument('--smiles-column', type=str, default='SMILES',
                       help='Column name for SMILES in input file')
    parser.add_argument('--protein-column', type=str, default='Protein_Sequence',
                       help='Column name for protein sequences in input file')
    parser.add_argument('--compound-id-column', type=str, default='Compound_ID',
                       help='Column name for compound IDs (optional)')
    parser.add_argument('--target-id-column', type=str, default='Target_ID',
                       help='Column name for target IDs (optional)')
    
    # Processing parameters
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for inference')
    parser.add_argument('--max-samples', type=int,
                       help='Maximum number of samples to process')
    parser.add_argument('--validate-inputs', action='store_true', default=True,
                       help='Validate SMILES and protein sequences')
    parser.add_argument('--skip-invalid', action='store_true', default=True,
                       help='Skip invalid inputs instead of failing')
    
    # Ensemble parameters
    parser.add_argument('--ensemble-method', type=str, default='weighted_average',
                       choices=['weighted_average', 'simple_average', 'median'],
                       help='Ensemble method (if using multiple models)')
    parser.add_argument('--ensemble-weights', nargs='+', type=float,
                       help='Weights for ensemble models')
    parser.add_argument('--return-individual', action='store_true',
                       help='Return individual model predictions in ensemble')
    
    # Output parameters
    parser.add_argument('--output-file', type=str, default='predictions.csv',
                       help='Output file path')
    parser.add_argument('--output-format', type=str, default='csv',
                       choices=['csv', 'json', 'xlsx'],
                       help='Output file format')
    parser.add_argument('--include-confidence', action='store_true', default=True,
                       help='Include confidence scores in output')
    parser.add_argument('--include-properties', action='store_true',
                       help='Include molecular and protein properties')
    parser.add_argument('--save-structures', action='store_true',
                       help='Save molecular structure images')
    parser.add_argument('--structures-dir', type=str, default='./results/structures',
                       help='Directory to save molecular structures')
    
    # Analysis and filtering
    parser.add_argument('--min-confidence', type=float, default=0.0,
                       help='Minimum confidence threshold for predictions')
    parser.add_argument('--affinity-range', nargs=2, type=float,
                       help='Filter predictions by affinity range [min, max]')
    parser.add_argument('--drug-like-only', action='store_true',
                       help='Only predict for drug-like molecules')
    
    # Performance and monitoring
    parser.add_argument('--profile-performance', action='store_true',
                       help='Profile inference performance')
    parser.add_argument('--progress-interval', type=int, default=100,
                       help='Progress reporting interval')
    
    # System parameters
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device for inference')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data processing workers')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    parser.add_argument('--log-file', type=str,
                       help='Log file path (default: auto-generated)')
    
    return parser.parse_args()


def validate_arguments(args):
    """Validate command line arguments."""
    errors = []
    
    # Check single prediction requirements
    if args.smiles and not args.protein_sequence:
        errors.append("--protein-sequence is required when using --smiles")
    
    # Check input file requirements
    if args.input_file and not os.path.exists(args.input_file):
        errors.append(f"Input file not found: {args.input_file}")
    
    # Check model paths
    if args.model_path and not os.path.exists(args.model_path):
        errors.append(f"Model file not found: {args.model_path}")
    
    if args.ensemble_config and not os.path.exists(args.ensemble_config):
        errors.append(f"Ensemble config file not found: {args.ensemble_config}")
    
    if args.ensemble_models:
        for path in args.ensemble_models:
            if not os.path.exists(path):
                errors.append(f"Ensemble model file not found: {path}")
    
    # Check ensemble weights
    if args.ensemble_weights and args.ensemble_models:
        if len(args.ensemble_weights) != len(args.ensemble_models):
            errors.append("Number of ensemble weights must match number of models")
    
    if errors:
        for error in errors:
            print(f"Error: {error}")
        return False
    
    return True


def setup_device(device_arg: str) -> str:
    """Setup computation device."""
    if device_arg == 'auto':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_arg


def load_predictor(args, device: str, logger):
    """Load the appropriate predictor based on arguments."""
    if args.model_path:
        # Single model predictor
        logger.info(f"Loading single model from {args.model_path}")
        predictor = DTAPredictor(args.model_path, device=device)
        predictor.load_model()
        return predictor
    
    elif args.ensemble_config:
        # Ensemble from config file
        logger.info(f"Loading ensemble from config {args.ensemble_config}")
        predictor = EnsembleDTAPredictor.load_from_config(args.ensemble_config, device=device)
        predictor.load_models()
        return predictor
    
    elif args.ensemble_models:
        # Ensemble from model paths
        logger.info(f"Creating ensemble from {len(args.ensemble_models)} models")
        
        model_configs = []
        for path in args.ensemble_models:
            model_configs.append({'model_path': path})
        
        weights = args.ensemble_weights or [1.0 / len(args.ensemble_models)] * len(args.ensemble_models)
        
        predictor = EnsembleDTAPredictor(
            model_configs=model_configs,
            ensemble_method=args.ensemble_method,
            weights=weights,
            device=device
        )
        predictor.load_models()
        return predictor
    
    else:
        raise ValueError("No valid model configuration provided")


def load_input_data(args, logger) -> List[Tuple[str, str, str, str]]:
    """Load input data for inference.
    
    Returns:
        List of tuples: (smiles, protein_sequence, compound_id, target_id)
    """
    if args.input_file:
        logger.info(f"Loading input data from {args.input_file}")
        
        # Read input file
        if args.input_file.endswith('.csv'):
            df = pd.read_csv(args.input_file)
        elif args.input_file.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(args.input_file)
        else:
            raise ValueError(f"Unsupported file format: {args.input_file}")
        
        # Check required columns
        if args.smiles_column not in df.columns:
            raise ValueError(f"SMILES column '{args.smiles_column}' not found in input file")
        if args.protein_column not in df.columns:
            raise ValueError(f"Protein column '{args.protein_column}' not found in input file")
        
        # Extract data
        data = []
        for idx, row in df.iterrows():
            smiles = str(row[args.smiles_column]).strip()
            protein_seq = str(row[args.protein_column]).strip()
            
            # Get optional IDs
            compound_id = str(row.get(args.compound_id_column, f"Compound_{idx+1}"))
            target_id = str(row.get(args.target_id_column, f"Target_{idx+1}"))
            
            data.append((smiles, protein_seq, compound_id, target_id))
        
        # Apply max_samples limit
        if args.max_samples and len(data) > args.max_samples:
            data = data[:args.max_samples]
            logger.info(f"Limited to {args.max_samples} samples")
        
        logger.info(f"Loaded {len(data)} drug-target pairs")
        return data
    
    elif args.smiles and args.protein_sequence:
        # Single prediction
        compound_id = args.compound_name or "Compound_1"
        target_id = args.target_name or "Target_1"
        
        return [(args.smiles, args.protein_sequence, compound_id, target_id)]
    
    else:
        raise ValueError("No input data provided")


def validate_input_data(data: List[Tuple[str, str, str, str]], args, logger) -> List[Tuple[str, str, str, str]]:
    """Validate input SMILES and protein sequences."""
    if not args.validate_inputs:
        return data
    
    logger.info("Validating input data...")
    
    validated_data = []
    invalid_count = 0
    
    molecular_processor = MolecularProcessor()
    protein_processor = ProteinProcessor()
    
    for smiles, protein_seq, compound_id, target_id in data:
        is_valid = True
        
        # Validate SMILES
        if not molecular_processor.smiles_to_mol(smiles):
            logger.warning(f"Invalid SMILES for {compound_id}: {smiles}")
            is_valid = False
        
        # Check drug-likeness if requested
        if args.drug_like_only and is_valid:
            if not validate_drug_molecule(smiles):
                logger.warning(f"Non-drug-like molecule {compound_id}: {smiles}")
                is_valid = False
        
        # Validate protein sequence
        if not protein_processor.validate_sequence(protein_seq):
            logger.warning(f"Invalid protein sequence for {target_id}: {protein_seq[:50]}...")
            is_valid = False
        
        if is_valid:
            validated_data.append((smiles, protein_seq, compound_id, target_id))
        else:
            invalid_count += 1
            if not args.skip_invalid:
                raise ValueError(f"Invalid input data found. Use --skip-invalid to continue.")
    
    logger.info(f"Validation complete: {len(validated_data)} valid, {invalid_count} invalid")
    return validated_data


def calculate_properties(smiles: str, protein_seq: str, logger) -> Dict:
    """Calculate molecular and protein properties."""
    properties = {}
    
    try:
        # Molecular properties
        from utils.molecular import calculate_molecular_properties
        mol_props = calculate_molecular_properties(smiles)
        properties.update({f"mol_{k}": v for k, v in mol_props.items()})
    except Exception as e:
        logger.warning(f"Failed to calculate molecular properties: {e}")
    
    try:
        # Protein properties
        from utils.protein import calculate_protein_properties
        prot_props = calculate_protein_properties(protein_seq)
        properties.update({f"prot_{k}": v for k, v in prot_props.items()})
    except Exception as e:
        logger.warning(f"Failed to calculate protein properties: {e}")
    
    return properties


def run_inference(predictor, data: List[Tuple[str, str, str, str]], args, logger) -> List[Dict]:
    """Run inference on the data."""
    logger.info(f"Running inference on {len(data)} samples...")
    
    # Prepare drug-protein pairs
    drug_protein_pairs = [(smiles, protein_seq) for smiles, protein_seq, _, _ in data]
    
    # Run predictions
    start_time = time.time()
    
    if hasattr(predictor, 'predict_batch'):
        # Batch prediction
        results = predictor.predict_batch(
            drug_protein_pairs, 
            batch_size=args.batch_size,
            return_individual=args.return_individual
        )
    else:
        # Single predictions
        results = []
        for i, (smiles, protein_seq) in enumerate(drug_protein_pairs):
            if i % args.progress_interval == 0:
                logger.info(f"Processed {i}/{len(drug_protein_pairs)} samples...")
            
            result = predictor.predict_single(smiles, protein_seq)
            results.append(result)
    
    inference_time = time.time() - start_time
    
    # Combine with metadata
    enriched_results = []
    for i, result in enumerate(results):
        smiles, protein_seq, compound_id, target_id = data[i]
        
        enriched_result = {
            'compound_id': compound_id,
            'target_id': target_id,
            'smiles': smiles,
            'protein_sequence': protein_seq[:100] + '...' if len(protein_seq) > 100 else protein_seq,
            **result
        }
        
        # Add properties if requested
        if args.include_properties:
            properties = calculate_properties(smiles, protein_seq, logger)
            enriched_result.update(properties)
        
        enriched_results.append(enriched_result)
    
    logger.info(f"Inference completed in {inference_time:.2f} seconds")
    logger.info(f"Average time per prediction: {inference_time/len(data):.4f} seconds")
    
    return enriched_results


def filter_predictions(results: List[Dict], args, logger) -> List[Dict]:
    """Filter predictions based on criteria."""
    if not (args.min_confidence or args.affinity_range):
        return results
    
    logger.info("Applying prediction filters...")
    
    filtered_results = []
    
    for result in results:
        # Check confidence threshold
        if args.min_confidence and result.get('confidence', 0) < args.min_confidence:
            continue
        
        # Check affinity range
        if args.affinity_range:
            affinity = result.get('affinity') or result.get('ensemble_affinity')
            if affinity is None:
                continue
            if not (args.affinity_range[0] <= affinity <= args.affinity_range[1]):
                continue
        
        filtered_results.append(result)
    
    logger.info(f"Filtering complete: {len(filtered_results)}/{len(results)} predictions retained")
    return filtered_results


def save_molecular_structures(results: List[Dict], args, logger):
    """Save molecular structure images."""
    if not args.save_structures:
        return
    
    logger.info("Saving molecular structures...")
    
    structures_dir = Path(args.structures_dir)
    structures_dir.mkdir(parents=True, exist_ok=True)
    
    successful_saves = 0
    
    for result in results:
        try:
            smiles = result['smiles']
            compound_id = result['compound_id']
            
            # Generate structure image
            img_path = structures_dir / f"{compound_id}_structure.png"
            
            success = plot_molecular_structure(
                smiles,
                title=f"{compound_id}",
                save_path=str(img_path)
            )
            
            if success:
                successful_saves += 1
                result['structure_image'] = str(img_path)
                
        except Exception as e:
            logger.warning(f"Failed to save structure for {result.get('compound_id', 'unknown')}: {e}")
    
    logger.info(f"Saved {successful_saves} molecular structures to {structures_dir}")


def save_results(results: List[Dict], args, logger):
    """Save inference results to file."""
    logger.info(f"Saving results to {args.output_file}")
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if args.output_format == 'csv':
        # Convert to DataFrame and save as CSV
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
    
    elif args.output_format == 'json':
        # Save as JSON
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    elif args.output_format == 'xlsx':
        # Save as Excel
        df = pd.DataFrame(results)
        df.to_excel(output_path, index=False)
    
    logger.info(f"Results saved to {output_path}")


def interactive_mode(predictor, logger):
    """Interactive mode for single predictions."""
    logger.info("Starting interactive mode...")
    print("\n" + "="*60)
    print("ENHANCED DTA PREDICTION - INTERACTIVE MODE")
    print("="*60)
    print("Enter 'quit' or 'exit' to stop")
    print()
    
    while True:
        try:
            # Get input
            print("Enter SMILES string:")
            smiles = input("> ").strip()
            
            if smiles.lower() in ['quit', 'exit']:
                break
            
            print("Enter protein sequence:")
            protein_seq = input("> ").strip()
            
            if protein_seq.lower() in ['quit', 'exit']:
                break
            
            # Make prediction
            print("Making prediction...")
            start_time = time.time()
            
            result = predictor.predict_single(smiles, protein_seq)
            
            prediction_time = time.time() - start_time
            
            # Display results
            print("\n" + "-"*40)
            print("PREDICTION RESULTS")
            print("-"*40)
            
            if hasattr(predictor, 'ensemble_method'):
                print(f"Ensemble Affinity: {result.get('ensemble_affinity', 'N/A'):.4f}")
                print(f"Confidence: {result.get('ensemble_confidence', 'N/A'):.4f}")
                print(f"Method: {result.get('ensemble_method', 'N/A')}")
            else:
                print(f"Predicted Affinity: {result.get('affinity', 'N/A'):.4f}")
                print(f"Confidence: {result.get('confidence', 'N/A'):.4f}")
            
            print(f"Prediction Time: {prediction_time:.4f} seconds")
            
            if 'error' in result:
                print(f"Error: {result['error']}")
            
            print("-"*40)
            print()
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            print()


def print_summary_statistics(results: List[Dict], logger):
    """Print summary statistics of predictions."""
    if not results:
        return
    
    # Extract affinities
    affinities = []
    confidences = []
    
    for result in results:
        affinity = result.get('affinity') or result.get('ensemble_affinity')
        confidence = result.get('confidence') or result.get('ensemble_confidence')
        
        if affinity is not None:
            affinities.append(affinity)
        if confidence is not None:
            confidences.append(confidence)
    
    if affinities:
        affinities = np.array(affinities)
        logger.info("Prediction Summary Statistics:")
        logger.info(f"  Total predictions: {len(results)}")
        logger.info(f"  Valid predictions: {len(affinities)}")
        logger.info(f"  Mean affinity: {np.mean(affinities):.4f}")
        logger.info(f"  Std affinity: {np.std(affinities):.4f}")
        logger.info(f"  Min affinity: {np.min(affinities):.4f}")
        logger.info(f"  Max affinity: {np.max(affinities):.4f}")
        
        if confidences:
            confidences = np.array(confidences)
            logger.info(f"  Mean confidence: {np.mean(confidences):.4f}")
            logger.info(f"  Min confidence: {np.min(confidences):.4f}")


def main():
    """Main inference function."""
    # Parse and validate arguments
    args = parse_arguments()
    
    if not validate_arguments(args):
        return 1
    
    # Setup device
    device = setup_device(args.device)
    
    # Setup logging
    if args.log_file:
        log_file = args.log_file
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f'./logs/inference_{timestamp}.log'
    
    # Create logs directory
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger(
        name='DTAInference',
        log_file=log_file,
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("DTA INFERENCE - ENHANCED DTA PROJECT")
    logger.info("="*80)
    logger.info(f"Device: {device}")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Load predictor
        predictor = load_predictor(args, device, logger)
        
        # Interactive mode
        if args.interactive:
            interactive_mode(predictor, logger)
            return 0
        
        # Load input data
        data = load_input_data(args, logger)
        
        # Validate input data
        validated_data = validate_input_data(data, args, logger)
        
        if not validated_data:
            logger.error("No valid input data found")
            return 1
        
        # Run inference
        log_memory_usage(logger, "Before inference")
        
        results = run_inference(predictor, validated_data, args, logger)
        
        log_memory_usage(logger, "After inference")
        
        # Filter predictions
        filtered_results = filter_predictions(results, args, logger)
        
        # Save molecular structures
        save_molecular_structures(filtered_results, args, logger)
        
        # Print summary
        print_summary_statistics(filtered_results, logger)
        
        # Save results
        save_results(filtered_results, args, logger)
        
        # Performance summary
        if args.profile_performance and hasattr(predictor, 'get_performance_stats'):
             try:
                perf_stats = predictor.get_performance_stats()
                logger.info("Performance Statistics:")
                for key, value in perf_stats.items():
                    logger.info(f"  {key}: {value}")
            except Exception as e:
                logger.warning(f"Failed to get performance stats: {e}")
        
        logger.info("="*80)
        logger.info("INFERENCE COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Total predictions: {len(results)}")
        logger.info(f"Valid predictions: {len(filtered_results)}")
        logger.info(f"Output file: {args.output_file}")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
