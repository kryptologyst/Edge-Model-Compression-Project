#!/usr/bin/env python3
"""Model compression script."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import set_seed, setup_logging, load_config, get_device
from models import create_model
from compression import ModelCompressor
from pipelines import create_data_pipeline
from runtimes import create_evaluator
from export import export_model_pipeline


def compress_model(
    model: nn.Module,
    config: DictConfig,
    device: torch.device
) -> nn.Module:
    """Apply compression techniques to a model.
    
    Args:
        model: Model to compress.
        config: Compression configuration.
        device: Device to use.
        
    Returns:
        nn.Module: Compressed model.
    """
    logger = logging.getLogger(__name__)
    
    # Create compressor
    compressor = ModelCompressor(config.compression)
    
    # Set calibration data for quantization
    if config.compression.quantization.enabled:
        data_pipeline = create_data_pipeline(config.data)
        _, _, test_dataset = data_pipeline.create_datasets(config.seed)
        test_loader = data_pipeline.create_data_loaders(
            test_dataset, test_dataset, test_dataset, 
            batch_size=32
        )[2]  # Get test loader
        
        compressor.quantization_manager.set_calibration_data(test_loader)
    
    # Apply compression
    logger.info("Applying compression techniques...")
    compressed_model = compressor.compress_model(model)
    
    # Get compression statistics
    stats = compressor.get_compression_stats(model, compressed_model)
    logger.info(f"Compression statistics: {stats}")
    
    return compressed_model


def main():
    """Main compression function."""
    parser = argparse.ArgumentParser(description="Compress edge model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/compression.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to trained model"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for compressed models"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logging(
        level=config.logging.level,
        log_file=os.path.join(args.output_dir, "compression.log")
    )
    
    # Set seed for reproducibility
    set_seed(config.seed)
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load trained model
    logger.info(f"Loading model from {args.model_path}")
    model = create_model(
        architecture=config.model.architecture,
        num_classes=config.model.num_classes,
        width_multiplier=config.model.get("width_multiplier", 1.0)
    )
    
    # Load model weights
    if args.model_path.endswith('.pth'):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    else:
        model = torch.load(args.model_path, map_location=device)
    
    model = model.to(device)
    model.eval()
    
    # Apply compression
    compressed_model = compress_model(model, config, device)
    
    # Save compressed model
    compressed_model_path = os.path.join(args.output_dir, "compressed_model.pth")
    torch.save(compressed_model.state_dict(), compressed_model_path)
    torch.save(compressed_model, os.path.join(args.output_dir, "compressed_model_full.pth"))
    
    logger.info(f"Compressed model saved to {compressed_model_path}")
    
    # Export to edge formats
    logger.info("Exporting to edge formats...")
    export_config = {
        "formats": config.export.formats,
        "input_shape": config.model.input_size,
        "tflite_quantization": config.export.get("tflite_quantization", None)
    }
    
    exported_models = export_model_pipeline(
        compressed_model, 
        export_config, 
        os.path.join(args.output_dir, "exported")
    )
    
    logger.info(f"Exported models: {exported_models}")
    
    # Evaluate compressed model
    logger.info("Evaluating compressed model...")
    data_pipeline = create_data_pipeline(config.data)
    _, _, test_dataset = data_pipeline.create_datasets(config.seed)
    test_loader = data_pipeline.create_data_loaders(
        test_dataset, test_dataset, test_dataset, 
        batch_size=32
    )[2]  # Get test loader
    
    evaluator = create_evaluator(config.evaluation)
    results = evaluator.evaluate_model(compressed_model, test_loader, "compressed")
    
    logger.info(f"Compressed model evaluation results: {results}")
    
    # Save results
    import json
    with open(os.path.join(args.output_dir, "compression_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("Compression completed successfully!")


if __name__ == "__main__":
    main()
