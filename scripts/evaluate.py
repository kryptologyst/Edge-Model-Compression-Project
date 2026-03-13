#!/usr/bin/env python3
"""Model evaluation script."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import set_seed, setup_logging, load_config, get_device
from models import create_model
from pipelines import create_data_pipeline
from runtimes import create_evaluator


def evaluate_models(
    model_paths: List[str],
    config: DictConfig,
    device: torch.device
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple models.
    
    Args:
        model_paths: List of model file paths.
        config: Evaluation configuration.
        device: Device to use.
        
    Returns:
        Dict[str, Dict[str, float]]: Evaluation results for each model.
    """
    logger = logging.getLogger(__name__)
    
    # Create data pipeline
    data_pipeline = create_data_pipeline(config.data)
    _, _, test_dataset = data_pipeline.create_datasets(config.seed)
    test_loader = data_pipeline.create_data_loaders(
        test_dataset, test_dataset, test_dataset, 
        batch_size=32
    )[2]  # Get test loader
    
    # Create evaluator
    evaluator = create_evaluator(config.evaluation)
    
    # Evaluate each model
    results = {}
    models = {}
    
    for model_path in model_paths:
        model_name = os.path.basename(model_path).replace('.pth', '').replace('.pt', '')
        logger.info(f"Evaluating {model_name}...")
        
        # Create model
        model = create_model(
            architecture=config.model.architecture,
            num_classes=config.model.num_classes,
            width_multiplier=config.model.get("width_multiplier", 1.0)
        )
        
        # Load model weights
        if model_path.endswith('.pth'):
            model.load_state_dict(torch.load(model_path, map_location=device))
        else:
            model = torch.load(model_path, map_location=device)
        
        model = model.to(device)
        model.eval()
        
        # Evaluate model
        model_results = evaluator.evaluate_model(model, test_loader, model_name)
        results[model_name] = model_results
        models[model_name] = model
    
    # Create comparison report
    if len(models) > 1:
        logger.info("Creating comparison report...")
        evaluator.create_comparison_report(results, os.path.join("assets", "comparison"))
    
    return results


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate edge models")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/baseline.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-paths",
        nargs="+",
        required=True,
        help="Paths to model files to evaluate"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for evaluation results"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logging(
        level=config.logging.level,
        log_file=os.path.join(args.output_dir, "evaluation.log")
    )
    
    # Set seed for reproducibility
    set_seed(config.seed)
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create assets directory
    os.makedirs("assets", exist_ok=True)
    
    # Evaluate models
    logger.info("Starting model evaluation...")
    results = evaluate_models(args.model_paths, config, device)
    
    # Print results summary
    logger.info("Evaluation Results Summary:")
    logger.info("=" * 50)
    
    for model_name, model_results in results.items():
        logger.info(f"\n{model_name}:")
        for metric, value in model_results.items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.4f}")
            else:
                logger.info(f"  {metric}: {value}")
    
    # Save results
    import json
    with open(os.path.join(args.output_dir, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Evaluation results saved to {args.output_dir}/evaluation_results.json")
    logger.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
