"""Data pipeline for synthetic data generation and processing."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split


class SyntheticDataset(Dataset):
    """Synthetic dataset for testing and demonstration."""
    
    def __init__(
        self,
        num_samples: int = 10000,
        num_classes: int = 1000,
        input_size: Tuple[int, int, int] = (3, 224, 224),
        transform: Optional[transforms.Compose] = None,
        seed: int = 42
    ):
        """Initialize synthetic dataset.
        
        Args:
            num_samples: Number of samples to generate.
            num_classes: Number of classes.
            input_size: Input tensor size (C, H, W).
            transform: Optional transforms to apply.
            seed: Random seed for reproducibility.
        """
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.input_size = input_size
        self.transform = transform
        
        # Set seed for reproducibility
        np.random.seed(seed)
        
        # Generate synthetic data
        self._generate_data()
    
    def _generate_data(self) -> None:
        """Generate synthetic data."""
        # Generate random images (simulating real image data)
        self.images = []
        self.labels = []
        
        for i in range(self.num_samples):
            # Generate random image data
            if self.input_size[0] == 3:  # RGB
                image = np.random.randint(0, 256, self.input_size, dtype=np.uint8)
            else:  # Grayscale
                image = np.random.randint(0, 256, (self.input_size[1], self.input_size[2]), dtype=np.uint8)
            
            # Generate random label
            label = np.random.randint(0, self.num_classes)
            
            self.images.append(image)
            self.labels.append(label)
        
        self.images = np.array(self.images)
        self.labels = np.array(self.labels)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get item by index.
        
        Args:
            idx: Index of the item.
            
        Returns:
            Tuple[torch.Tensor, int]: Image tensor and label.
        """
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert to PIL Image for transforms
        if self.input_size[0] == 3:  # RGB
            image = Image.fromarray(image.transpose(1, 2, 0))
        else:  # Grayscale
            image = Image.fromarray(image, mode='L')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            # Default transform
            image = transforms.ToTensor()(image)
        
        return image, label


class DataPipeline:
    """Data pipeline for loading and processing data."""
    
    def __init__(self, config: Dict):
        """Initialize data pipeline.
        
        Args:
            config: Data configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Data parameters
        self.dataset_name = config.get("dataset", "synthetic")
        self.data_dir = config.get("data_dir", "data/raw")
        self.num_samples = config.get("num_samples", 10000)
        self.num_classes = config.get("num_classes", 1000)
        self.input_size = config.get("input_size", [3, 224, 224])
        
        # Split ratios
        self.train_split = config.get("train_split", 0.8)
        self.val_split = config.get("val_split", 0.1)
        self.test_split = config.get("test_split", 0.1)
        
        # Augmentation settings
        self.augmentation_config = config.get("augmentation", {})
        
        # Create transforms
        self._create_transforms()
    
    def _create_transforms(self) -> None:
        """Create data transforms."""
        # Training transforms
        train_transforms = [
            transforms.Resize((self.input_size[1], self.input_size[2])),
        ]
        
        if self.augmentation_config.get("enabled", False):
            if self.augmentation_config.get("rotation", 0) > 0:
                train_transforms.append(
                    transforms.RandomRotation(self.augmentation_config["rotation"])
                )
            
            if self.augmentation_config.get("horizontal_flip", False):
                train_transforms.append(transforms.RandomHorizontalFlip())
            
            if self.augmentation_config.get("color_jitter", 0) > 0:
                train_transforms.append(
                    transforms.ColorJitter(
                        brightness=self.augmentation_config["color_jitter"],
                        contrast=self.augmentation_config["color_jitter"],
                        saturation=self.augmentation_config["color_jitter"],
                        hue=self.augmentation_config["color_jitter"]
                    )
                )
        
        train_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.train_transform = transforms.Compose(train_transforms)
        
        # Validation/test transforms
        val_transforms = [
            transforms.Resize((self.input_size[1], self.input_size[2])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
        
        self.val_transform = transforms.Compose(val_transforms)
    
    def create_datasets(self, seed: int = 42) -> Tuple[Dataset, Dataset, Dataset]:
        """Create train, validation, and test datasets.
        
        Args:
            seed: Random seed for reproducibility.
            
        Returns:
            Tuple[Dataset, Dataset, Dataset]: Train, validation, and test datasets.
        """
        if self.dataset_name == "synthetic":
            return self._create_synthetic_datasets(seed)
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")
    
    def _create_synthetic_datasets(self, seed: int) -> Tuple[Dataset, Dataset, Dataset]:
        """Create synthetic datasets.
        
        Args:
            seed: Random seed for reproducibility.
            
        Returns:
            Tuple[Dataset, Dataset, Dataset]: Train, validation, and test datasets.
        """
        # Create full dataset
        full_dataset = SyntheticDataset(
            num_samples=self.num_samples,
            num_classes=self.num_classes,
            input_size=tuple(self.input_size),
            transform=None,  # We'll apply transforms in data loaders
            seed=seed
        )
        
        # Split dataset
        train_size = int(self.train_split * self.num_samples)
        val_size = int(self.val_split * self.num_samples)
        test_size = self.num_samples - train_size - val_size
        
        train_indices, temp_indices = train_test_split(
            range(self.num_samples),
            train_size=train_size,
            random_state=seed
        )
        
        val_indices, test_indices = train_test_split(
            temp_indices,
            train_size=val_size,
            random_state=seed
        )
        
        # Create subset datasets
        train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
        test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
        
        # Apply transforms
        train_dataset.dataset.transform = self.train_transform
        val_dataset.dataset.transform = self.val_transform
        test_dataset.dataset.transform = self.val_transform
        
        self.logger.info(f"Created datasets - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_data_loaders(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        test_dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 4
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create data loaders.
        
        Args:
            train_dataset: Training dataset.
            val_dataset: Validation dataset.
            test_dataset: Test dataset.
            batch_size: Batch size.
            num_workers: Number of worker processes.
            
        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]: Train, validation, and test data loaders.
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader


class StreamingDataGenerator:
    """Generator for streaming data simulation."""
    
    def __init__(
        self,
        input_size: Tuple[int, int, int] = (3, 224, 224),
        num_classes: int = 1000,
        batch_size: int = 1
    ):
        """Initialize streaming data generator.
        
        Args:
            input_size: Input tensor size (C, H, W).
            num_classes: Number of classes.
            batch_size: Batch size for streaming.
        """
        self.input_size = input_size
        self.num_classes = num_classes
        self.batch_size = batch_size
    
    def generate_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate a batch of streaming data.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Batch of images and labels.
        """
        # Generate random batch
        images = torch.randn(self.batch_size, *self.input_size)
        labels = torch.randint(0, self.num_classes, (self.batch_size,))
        
        return images, labels
    
    def __iter__(self):
        """Make generator iterable."""
        return self
    
    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate next batch."""
        return self.generate_batch()


def create_data_pipeline(config: Dict) -> DataPipeline:
    """Create data pipeline from configuration.
    
    Args:
        config: Data configuration.
        
    Returns:
        DataPipeline: Configured data pipeline.
    """
    return DataPipeline(config)
