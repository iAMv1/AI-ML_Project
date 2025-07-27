#!/usr/bin/env python3
"""
Drug Generation Script for Enhanced DTA Project
Generate novel drug molecules using trained generation models.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from generation.drug_generator import DrugGenerator, ConditionalDrugGenerator
from inference.predictor import DTAPredictor
from utils.logging_utils import setup_logger
from utils.molecular import MolecularProcessor, validate_drug_molecule
from utils.visualization import plot_molecular_structure


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate novel drug molecules",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Generator model
    parser.add_argument('--generator-path', type=str, required=True,
                       help='Path to trained generator model')
    parser.add_argument('--generator-type', type=str, default='vae',
                       choices=['vae', 'gan'],
                       help='Type of generator model')
    
    # Generation parameters
    parser.add_argument('--num-molecules', type=int, default=1000,
                       help='Number of molecules to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Sampling temperature')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Generation batch size')
    
    # Target-specific generation
    parser.add_argument('--target-protein', type=str,
                       help='Target protein sequence for conditional generation')
    parser.add_argument('--dta-predictor', type=str,
                       help='Path to DTA predictor for affinity-guided generation')
    parser.add_argument('--target-affinity', type=float, default=8.0,
                       help='Target affinity threshold')
    
    # Filtering options
    parser.add_argument('--filter-invalid', action='store_true', default=True,
                       help='Filter out invalid SMILES')
    parser.add_argument('--drug-like-only', action='store_true', default=True,
                       help='Only keep drug-like molecules')
    parser.add_argument('--diversity-threshold', type=float, default=0.7,
                       help='Similarity threshold for diversity filtering')
    
    # Output options
    parser.add_argument('--output-file', type=str, default='generated_molecules.csv',
                       help='Output file for generated molecules')
    parser.add_argument('--save-structures', action='store_true',
                       help='Save molecular structure images')
    parser.add_argument('--structures-dir', type=str, default='./results/generated_structures',
                       help='Directory for structure images')
    
    # Analysis options
    parser.add_argument('--analyze-properties', action='store_true', default=True,
                       help='Analyze molecular properties')
    parser.add_argument('--reference-set', type=str,
                       help='Reference dataset for novelty analysis')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--log-level', type=str, default='INFO',
                       help='Logging level')
    
    return parser.parse_args()


def load_generator(generator_path: str, generator_type: str) -> DrugGenerator:
    """Load trained generator model."""
    import torch
    
    checkpoint = torch.load(generator_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    generator = DrugGenerator(config, generator_type)
    generator.load_generator(generator_path)
    
    return generator


def generate_molecules(generator: DrugGenerator, args, logger) -> list:
    """Generate molecules using the generator."""
    logger.info(f"Generating {args.num_molecules} molecules...")
    
    if args.target_protein:
        # Conditional generation
        logger.info("Using target-conditional generation")
        if isinstance(generator, ConditionalDrugGenerator):
            molecules = generator.generate_for_target(
                args.target_protein, 
                args.num_molecules,
                args.temperature
            )
        else:
            logger.warning("Generator doesn't support conditional generation, using standard generation")
            molecules = generator.generate_molecules(args.num_molecules, args.temperature)
    else:
        # Standard generation
        molecules = generator.generate_molecules(args.num_molecules, args.temperature)
    
    logger.info(f"Generated {len(molecules)} molecules")
    return molecules


def filter_molecules(molecules: list, args, logger) -> list:
    """Filter generated molecules based on criteria."""
    logger.info("Filtering generated molecules...")
    
    mol_processor = MolecularProcessor()
    filtered = []
    
    for smiles in molecules:
        # Validity check
        if args.filter_invalid:
            if not mol_processor.smiles_to_mol(smiles):
                continue
        
        # Drug-likeness check
        if args.drug_like_only:
            if not validate_drug_molecule(smiles):
                continue
        
        # Diversity check
        if args.diversity_threshold > 0 and filtered:
            if is_too_similar(smiles, filtered[-10:], args.diversity_threshold):  # Check against last 10
                continue
        
        filtered.append(smiles)
    
    logger.info(f"Filtered to {len(filtered)} molecules")
    return filtered


def is_too_similar(smiles: str, reference_smiles: list, threshold: float) -> bool:
    """Check if molecule is too similar to reference set."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit import DataStructs
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return True
        
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2)
        
        for ref_smiles in reference_smiles:
            ref_mol = Chem.MolFromSmiles(ref_smiles)
            if ref_mol:
                ref_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(ref_mol, 2)
                similarity = DataStructs.TanimotoSimilarity(fp, ref_fp)
                if similarity > threshold:
                    return True
        
        return False
    except:
        return True


def predict_affinities(molecules: list, args, logger) -> list:
    """Predict affinities for generated molecules."""
    if not args.dta_predictor or not args.target_protein:
        return [None] * len(molecules)
    
    logger.info("Predicting affinities for generated molecules...")
    
    # Load DTA predictor
    predictor = DTAPredictor(args.dta_predictor)
    predictor.load_model()
    
    affinities = []
    protein_sequence = args.target_protein
    
    for smiles in molecules:
        try:
            result = predictor.predict_single(smiles, protein_sequence)
            affinity = result.get('affinity', 0.0)
            affinities.append(affinity)
        except:
            affinities.append(0.0)
    
    logger.info(f"Predicted affinities for {len(affinities)} molecules")
    return affinities


def analyze_properties(molecules: list, logger) -> pd.DataFrame:
    """Analyze molecular properties of generated molecules."""
    logger.info("Analyzing molecular properties...")
    
    from utils.molecular import calculate_molecular_properties
    
    properties_list = []
    
    for i, smiles in enumerate(molecules):
        try:
            props = calculate_molecular_properties(smiles)
            props_dict = {
                'molecule_id': f'mol_{i+1:04d}',
                'smiles': smiles,
                **props
            }
            properties_list.append(props_dict)
        except Exception as e:
            logger.warning(f"Failed to calculate properties for {smiles}: {e}")
    
    df = pd.DataFrame(properties_list)
    
    # Log summary statistics
    if not df.empty:
        logger.info("Property Statistics:")
        for col in ['molecular_weight', 'logp', 'tpsa']:
            if col in df.columns:
                logger.info(f"  {col}: {df[col].mean():.2f} ± {df[col].std():.2f}")
    
    return df


def save_molecular_structures(molecules: list, structures_dir: str, logger, max_structures: int = 50):
    """Save molecular structure images."""
    logger.info(f"Saving molecular structures to {structures_dir}...")
    
    Path(structures_dir).mkdir(parents=True, exist_ok=True)
    
    # Limit number of structures to save
    molecules_to_save = molecules[:max_structures]
    
    saved_count = 0
    for i, smiles in enumerate(molecules_to_save):
        try:
            structure_path = Path(structures_dir) / f'molecule_{i+1:04d}.png'
            result = plot_molecular_structure(
                smiles, 
                title=f"Molecule {i+1}",
                save_path=str(structure_path)
            )
            if result:
                saved_count += 1
        except Exception as e:
            logger.warning(f"Failed to save structure for molecule {i+1}: {e}")
    
    logger.info(f"Saved {saved_count} molecular structures")


def calculate_generation_metrics(molecules: list, reference_molecules: list = None) -> dict:
    """Calculate generation quality metrics."""
    from generation.utils import calculate_generation_metrics
    
    return calculate_generation_metrics(molecules, reference_molecules)


def main():
    """Main generation function."""
    args = parse_arguments()
    
    # Setup
    np.random.seed(args.seed)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='DrugGeneration',
        log_file=f'./logs/drug_generation_{timestamp}.log',
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("DRUG GENERATION - ENHANCED DTA PROJECT")
    logger.info("="*80)
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Load generator
        generator = load_generator(args.generator_path, args.generator_type)
        
        # Generate molecules
        molecules = generate_molecules(generator, args, logger)
        
        if not molecules:
            logger.error("No molecules generated")
            return 1
        
        # Filter molecules
        filtered_molecules = filter_molecules(molecules, args, logger)
        
        if not filtered_molecules:
            logger.error("No molecules passed filtering")
            return 1
        
        # Predict affinities (if requested)
        affinities = predict_affinities(filtered_molecules, args, logger)
        
        # Analyze properties
        properties_df = analyze_properties(filtered_molecules, logger)
        
        # Add affinities to properties
        if affinities and len(affinities) == len(filtered_molecules):
            properties_df['predicted_affinity'] = affinities
            
            # Filter by affinity if threshold provided
            if args.target_affinity > 0:
                high_affinity_mask = properties_df['predicted_affinity'] >= args.target_affinity
                properties_df = properties_df[high_affinity_mask]
                logger.info(f"Found {len(properties_df)} molecules with affinity >= {args.target_affinity}")
        
        # Save results
        properties_df.to_csv(args.output_file, index=False)
        logger.info(f"Results saved to {args.output_file}")
        
        # Save molecular structures
        if args.save_structures:
            molecules_for_structures = properties_df['smiles'].tolist()
            save_molecular_structures(molecules_for_structures, args.structures_dir, logger)
        
        # Calculate generation metrics
        reference_molecules = None
        if args.reference_set:
            try:
                ref_df = pd.read_csv(args.reference_set)
                reference_molecules = ref_df['SMILES'].tolist() if 'SMILES' in ref_df.columns else None
            except:
                logger.warning("Failed to load reference set")
        
        metrics = calculate_generation_metrics(filtered_molecules, reference_molecules)
        
        # Log results summary
        logger.info("="*80)
        logger.info("GENERATION COMPLETED")
        logger.info("="*80)
        logger.info(f"Total molecules generated: {len(molecules)}")
        logger.info(f"Molecules after filtering: {len(filtered_molecules)}")
        logger.info(f"Final molecules saved: {len(properties_df)}")
        
        if metrics:
            logger.info("Generation Metrics:")
            for metric_name, value in metrics.items():
                logger.info(f"  {metric_name}: {value:.4f}")
        
        if not properties_df.empty and 'predicted_affinity' in properties_df.columns:
            logger.info("Affinity Statistics:")
            logger.info(f"  Mean: {properties_df['predicted_affinity'].mean():.3f}")
            logger.info(f"  Max: {properties_df['predicted_affinity'].max():.3f}")
            logger.info(f"  High affinity (>={args.target_affinity}): {(properties_df['predicted_affinity'] >= args.target_affinity).sum()}")
        
        logger.info(f"Output file: {args.output_file}")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Drug generation failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
