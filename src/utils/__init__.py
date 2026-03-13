"""Core utilities for the Edge Model Compression project."""

import os
import random
import logging
from typing import Any, Dict, Optional, Union
import numpy as np
import torch
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.random.set_seed(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Preferred device ('cuda', 'cpu', 'mps'). If None, auto-detect.
        
    Returns:
        torch.device: The device to use for computation.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    return torch.device(device)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        level: Logging level.
        log_file: Optional log file path.
        
    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger("edge_compression")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        DictConfig: Loaded configuration.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    return OmegaConf.load(config_path)


def save_config(config: DictConfig, save_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration to save.
        save_path: Path to save configuration.
    """
    OmegaConf.save(config, save_path)


def get_model_size(model: Union[torch.nn.Module, tf.keras.Model]) -> float:
    """Calculate model size in MB.
    
    Args:
        model: PyTorch or TensorFlow model.
        
    Returns:
        float: Model size in megabytes.
    """
    if isinstance(model, torch.nn.Module):
        # PyTorch model
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size = (param_size + buffer_size) / (1024 * 1024)  # Convert to MB
    else:
        # TensorFlow model
        total_size = model.count_params() * 4 / (1024 * 1024)  # Assume float32
    
    return total_size


def count_parameters(model: Union[torch.nn.Module, tf.keras.Model]) -> int:
    """Count the number of parameters in a model.
    
    Args:
        model: PyTorch or TensorFlow model.
        
    Returns:
        int: Number of parameters.
    """
    if isinstance(model, torch.nn.Module):
        return sum(p.numel() for p in model.parameters())
    else:
        return model.count_params()


def create_directory_structure(base_path: str) -> None:
    """Create the standard directory structure for the project.
    
    Args:
        base_path: Base path for the project.
    """
    directories = [
        "data/raw",
        "data/processed", 
        "configs",
        "scripts",
        "tests",
        "assets",
        "demo",
        "docs",
        "logs",
        "checkpoints",
        "models"
    ]
    
    for directory in directories:
        full_path = os.path.join(base_path, directory)
        os.makedirs(full_path, exist_ok=True)


class PerformanceProfiler:
    """Simple performance profiler for measuring inference time and memory usage."""
    
    def __init__(self):
        self.reset()
    
    def reset(self) -> None:
        """Reset profiling statistics."""
        self.times = []
        self.memory_usage = []
    
    def start(self) -> None:
        """Start profiling."""
        self.start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        self.end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        if self.start_time:
            self.start_time.record()
        else:
            import time
            self.start_time_cpu = time.time()
    
    def end(self) -> float:
        """End profiling and return elapsed time.
        
        Returns:
            float: Elapsed time in milliseconds.
        """
        if self.start_time:
            self.end_time.record()
            torch.cuda.synchronize()
            elapsed_time = self.start_time.elapsed_time(self.end_time)
        else:
            import time
            elapsed_time = (time.time() - self.start_time_cpu) * 1000
        
        self.times.append(elapsed_time)
        return elapsed_time
    
    def get_stats(self) -> Dict[str, float]:
        """Get profiling statistics.
        
        Returns:
            Dict[str, float]: Statistics including mean, std, min, max times.
        """
        if not self.times:
            return {}
        
        times_array = np.array(self.times)
        return {
            "mean_time_ms": float(np.mean(times_array)),
            "std_time_ms": float(np.std(times_array)),
            "min_time_ms": float(np.min(times_array)),
            "max_time_ms": float(np.max(times_array)),
            "median_time_ms": float(np.median(times_array)),
            "p95_time_ms": float(np.percentile(times_array, 95)),
            "p99_time_ms": float(np.percentile(times_array, 99))
        }


def format_size(size_bytes: int) -> str:
    """Format file size in human readable format.
    
    Args:
        size_bytes: Size in bytes.
        
    Returns:
        str: Formatted size string.
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.2f}{size_names[i]}"


def validate_config(config: DictConfig) -> bool:
    """Validate configuration parameters.
    
    Args:
        config: Configuration to validate.
        
    Returns:
        bool: True if configuration is valid.
    """
    required_fields = ["model", "compression", "evaluation"]
    
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required configuration field: {field}")
    
    # Validate compression settings
    compression = config.compression
    if compression.get("quantization", {}).get("enabled", False):
        bits = compression.quantization.get("bits", 8)
        if bits not in [4, 8, 16]:
            raise ValueError("Quantization bits must be 4, 8, or 16")
    
    if compression.get("pruning", {}).get("enabled", False):
        sparsity = compression.pruning.get("sparsity", 0.5)
        if not 0 <= sparsity <= 1:
            raise ValueError("Pruning sparsity must be between 0 and 1")
    
    return True
