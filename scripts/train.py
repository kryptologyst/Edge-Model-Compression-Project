#!/usr/bin/env python3
"""Training script for edge model compression."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import set_seed, setup_logging, load_config, get_device, PerformanceProfiler
from models import create_model, get_model_info
from compression import ModelCompressor
from pipelines import create_data_pipeline
from runtimes import create_evaluator


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: DictConfig,
    device: torch.device
) -> nn.Module:
    """Train a model.
    
    Args:
        model: Model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        config: Training configuration.
        device: Device to train on.
        
    Returns:
        nn.Module: Trained model.
    """
    logger = logging.getLogger(__name__)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    # Learning rate scheduler
    if config.training.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.epochs
        )
    else:
        scheduler = None
    
    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(config.training.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
            
            if batch_idx % config.logging.log_interval == 0:
                logger.info(
                    f"Epoch {epoch}, Batch {batch_idx}, "
                    f"Loss: {loss.item():.4f}, "
                    f"Acc: {100. * train_correct / train_total:.2f}%"
                )
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        
        # Calculate metrics
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        logger.info(
            f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, "
            f"Val Acc: {val_acc:.2f}%, Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}"
        )
        
        # Learning rate scheduling
        if scheduler:
            scheduler.step()
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), "checkpoints/best_model.pth")
        else:
            patience_counter += 1
            
            if patience_counter >= config.training.early_stopping.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
    
    # Load best model
    model.load_state_dict(torch.load("checkpoints/best_model.pth"))
    return model


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train edge model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/baseline.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for models and logs"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logging(
        level=config.logging.level,
        log_file=os.path.join(args.output_dir, "training.log")
    )
    
    # Set seed for reproducibility
    set_seed(config.seed)
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create data pipeline
    data_pipeline = create_data_pipeline(config.data)
    train_dataset, val_dataset, test_dataset = data_pipeline.create_datasets(config.seed)
    
    train_loader, val_loader, test_loader = data_pipeline.create_data_loaders(
        train_dataset, val_dataset, test_dataset, config.training.batch_size
    )
    
    # Create model
    model = create_model(
        architecture=config.model.architecture,
        num_classes=config.model.num_classes,
        width_multiplier=config.model.get("width_multiplier", 1.0)
    )
    
    model = model.to(device)
    
    # Log model info
    model_info = get_model_info(model)
    logger.info(f"Model info: {model_info}")
    
    # Create checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)
    
    # Train model
    logger.info("Starting training...")
    trained_model = train_model(model, train_loader, val_loader, config, device)
    
    # Save final model
    torch.save(trained_model.state_dict(), os.path.join(args.output_dir, "final_model.pth"))
    torch.save(trained_model, os.path.join(args.output_dir, "final_model_full.pth"))
    
    # Evaluate model
    evaluator = create_evaluator(config.evaluation)
    results = evaluator.evaluate_model(trained_model, test_loader, "baseline")
    
    logger.info(f"Final evaluation results: {results}")
    
    # Save results
    import json
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
