"""Test suite for edge model compression."""

import pytest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import set_seed, get_device, get_model_size, count_parameters
from models import create_model, get_model_info
from compression import ModelCompressor, QuantizationManager, PruningManager
from pipelines import SyntheticDataset, StreamingDataGenerator


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting for reproducibility."""
        set_seed(42)
        rand1 = torch.randn(10)
        
        set_seed(42)
        rand2 = torch.randn(10)
        
        assert torch.allclose(rand1, rand2)
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
    
    def test_model_size_calculation(self):
        """Test model size calculation."""
        model = nn.Linear(10, 5)
        size = get_model_size(model)
        assert size > 0
        assert isinstance(size, float)
    
    def test_parameter_counting(self):
        """Test parameter counting."""
        model = nn.Linear(10, 5)
        count = count_parameters(model)
        assert count == 55  # 10*5 + 5 (bias)


class TestModels:
    """Test model creation and functionality."""
    
    def test_create_model(self):
        """Test model creation."""
        model = create_model("mobilenet_v2_edge", num_classes=10)
        assert isinstance(model, nn.Module)
        assert model.num_classes == 10
    
    def test_model_info(self):
        """Test model information extraction."""
        model = create_model("tiny_conv", num_classes=10)
        info = get_model_info(model)
        
        assert "total_parameters" in info
        assert "model_size_mb" in info
        assert info["total_parameters"] > 0
        assert info["model_size_mb"] > 0
    
    def test_model_forward_pass(self):
        """Test model forward pass."""
        model = create_model("tiny_conv", num_classes=10)
        model.eval()
        
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (1, 10)


class TestCompression:
    """Test compression techniques."""
    
    def test_quantization_manager(self):
        """Test quantization manager."""
        config = {
            "method": "ptq",
            "bits": 8
        }
        
        manager = QuantizationManager(config)
        assert manager.method == "ptq"
        assert manager.bits == 8
    
    def test_pruning_manager(self):
        """Test pruning manager."""
        config = {
            "method": "magnitude",
            "sparsity": 0.5,
            "global_pruning": True
        }
        
        manager = PruningManager(config)
        assert manager.method == "magnitude"
        assert manager.sparsity == 0.5
        assert manager.global_pruning is True
    
    def test_model_compressor(self):
        """Test model compressor."""
        config = {
            "quantization": {
                "enabled": True,
                "method": "ptq",
                "bits": 8
            },
            "pruning": {
                "enabled": True,
                "method": "magnitude",
                "sparsity": 0.5
            }
        }
        
        compressor = ModelCompressor(config)
        assert compressor.quantization_manager is not None
        assert compressor.pruning_manager is not None
    
    def test_model_compression(self):
        """Test model compression pipeline."""
        # Create a simple model
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2)
        )
        
        config = {
            "quantization": {
                "enabled": False
            },
            "pruning": {
                "enabled": True,
                "method": "magnitude",
                "sparsity": 0.5
            }
        }
        
        compressor = ModelCompressor(config)
        compressed_model = compressor.compress_model(model)
        
        # Check that compression was applied
        assert isinstance(compressed_model, nn.Module)
        
        # Get compression stats
        stats = compressor.get_compression_stats(model, compressed_model)
        assert "compression_ratio" in stats


class TestDataPipeline:
    """Test data pipeline functionality."""
    
    def test_synthetic_dataset(self):
        """Test synthetic dataset creation."""
        dataset = SyntheticDataset(
            num_samples=100,
            num_classes=10,
            input_size=(3, 32, 32)
        )
        
        assert len(dataset) == 100
        
        # Test data loading
        image, label = dataset[0]
        assert image.shape == (3, 32, 32)
        assert 0 <= label < 10
    
    def test_streaming_generator(self):
        """Test streaming data generator."""
        generator = StreamingDataGenerator(
            input_size=(3, 224, 224),
            num_classes=1000,
            batch_size=4
        )
        
        # Test batch generation
        images, labels = generator.generate_batch()
        assert images.shape == (4, 3, 224, 224)
        assert labels.shape == (4,)
    
    def test_data_pipeline_config(self):
        """Test data pipeline configuration."""
        config = {
            "dataset": "synthetic",
            "num_samples": 1000,
            "num_classes": 10,
            "input_size": [3, 32, 32],
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1
        }
        
        from pipelines import create_data_pipeline
        pipeline = create_data_pipeline(config)
        
        assert pipeline.dataset_name == "synthetic"
        assert pipeline.num_samples == 1000


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_pipeline(self):
        """Test end-to-end pipeline."""
        # Set seed for reproducibility
        set_seed(42)
        
        # Create model
        model = create_model("tiny_conv", num_classes=10)
        
        # Create synthetic data
        dataset = SyntheticDataset(
            num_samples=100,
            num_classes=10,
            input_size=(3, 32, 32)
        )
        
        # Create data loader
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=16, shuffle=True
        )
        
        # Test forward pass
        model.eval()
        for batch_idx, (data, target) in enumerate(data_loader):
            if batch_idx >= 2:  # Limit iterations
                break
            
            with torch.no_grad():
                output = model(data)
                assert output.shape == (data.shape[0], 10)
    
    def test_compression_pipeline(self):
        """Test compression pipeline."""
        # Create model
        model = create_model("tiny_conv", num_classes=10)
        
        # Compression config
        config = {
            "quantization": {
                "enabled": False
            },
            "pruning": {
                "enabled": True,
                "method": "magnitude",
                "sparsity": 0.3
            }
        }
        
        # Apply compression
        compressor = ModelCompressor(config)
        compressed_model = compressor.compress_model(model)
        
        # Test compressed model
        compressed_model.eval()
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = compressed_model(x)
            assert output.shape == (1, 10)


if __name__ == "__main__":
    pytest.main([__file__])
