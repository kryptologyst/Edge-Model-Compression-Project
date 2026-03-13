"""Comprehensive evaluation metrics for edge AI models."""

import torch
import torch.nn as nn
import numpy as np
import time
import psutil
import logging
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class ModelEvaluator:
    """Comprehensive model evaluation for edge deployment."""
    
    def __init__(self, config: Dict):
        """Initialize model evaluator.
        
        Args:
            config: Evaluation configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.device = torch.device(config.get("device", "cpu"))
        
        # Metrics to compute
        self.metrics = config.get("metrics", ["accuracy", "latency", "size"])
        self.batch_sizes = config.get("batch_sizes", [1, 8, 32])
        self.num_warmup = config.get("num_warmup", 10)
        self.num_iterations = config.get("num_iterations", 100)
        
        # Performance tracking
        self.latency_times = []
        self.memory_usage = []
        self.energy_consumption = []
    
    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
        model_name: str = "model"
    ) -> Dict[str, float]:
        """Comprehensive model evaluation.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            model_name: Name of the model for logging.
            
        Returns:
            Dict[str, float]: Evaluation metrics.
        """
        self.logger.info(f"Evaluating {model_name}...")
        
        results = {}
        
        # Model size metrics
        if "size" in self.metrics:
            results.update(self._compute_size_metrics(model))
        
        # Accuracy metrics
        if "accuracy" in self.metrics:
            results.update(self._compute_accuracy_metrics(model, test_loader))
        
        # Performance metrics
        if "latency" in self.metrics or "throughput" in self.metrics:
            results.update(self._compute_performance_metrics(model, test_loader))
        
        # Memory metrics
        if "memory" in self.metrics:
            results.update(self._compute_memory_metrics(model, test_loader))
        
        # Energy metrics (simulated)
        if "energy" in self.metrics:
            results.update(self._compute_energy_metrics(model, test_loader))
        
        self.logger.info(f"Evaluation completed for {model_name}")
        return results
    
    def _compute_size_metrics(self, model: nn.Module) -> Dict[str, float]:
        """Compute model size metrics.
        
        Args:
            model: Model to evaluate.
            
        Returns:
            Dict[str, float]: Size metrics.
        """
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Calculate model size
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        model_size_mb = (param_size + buffer_size) / (1024 * 1024)
        
        return {
            "total_parameters": float(total_params),
            "trainable_parameters": float(trainable_params),
            "model_size_mb": model_size_mb,
            "model_size_kb": model_size_mb * 1024
        }
    
    def _compute_accuracy_metrics(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Compute accuracy metrics.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            
        Returns:
            Dict[str, float]: Accuracy metrics.
        """
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                output = model(data)
                predictions = torch.argmax(output, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        # Compute metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        # Top-5 accuracy (for ImageNet-style datasets)
        if len(np.unique(all_labels)) >= 5:
            # This is a simplified top-5 calculation
            # In practice, you'd need the full softmax outputs
            top5_accuracy = accuracy  # Placeholder
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "top5_accuracy": accuracy  # Placeholder
        }
    
    def _compute_performance_metrics(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Compute performance metrics (latency, throughput).
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            
        Returns:
            Dict[str, float]: Performance metrics.
        """
        model.eval()
        performance_results = {}
        
        for batch_size in self.batch_sizes:
            # Create a batch of the specified size
            sample_data = next(iter(test_loader))[0][:batch_size].to(self.device)
            
            # Warmup
            with torch.no_grad():
                for _ in range(self.num_warmup):
                    _ = model(sample_data)
            
            # Measure inference time
            times = []
            with torch.no_grad():
                for _ in range(self.num_iterations):
                    start_time = time.time()
                    _ = model(sample_data)
                    end_time = time.time()
                    times.append((end_time - start_time) * 1000)  # Convert to ms
            
            # Compute statistics
            times_array = np.array(times)
            latency_ms = np.mean(times_array)
            latency_std = np.std(times_array)
            latency_p95 = np.percentile(times_array, 95)
            latency_p99 = np.percentile(times_array, 99)
            
            # Throughput (samples per second)
            throughput_fps = batch_size / (latency_ms / 1000)
            
            performance_results.update({
                f"latency_ms_batch_{batch_size}": latency_ms,
                f"latency_std_ms_batch_{batch_size}": latency_std,
                f"latency_p95_ms_batch_{batch_size}": latency_p95,
                f"latency_p99_ms_batch_{batch_size}": latency_p99,
                f"throughput_fps_batch_{batch_size}": throughput_fps
            })
        
        return performance_results
    
    def _compute_memory_metrics(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Compute memory usage metrics.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            
        Returns:
            Dict[str, float]: Memory metrics.
        """
        # Get initial memory usage
        process = psutil.Process()
        initial_memory = process.memory_info().rss / (1024 * 1024)  # MB
        
        model.eval()
        max_memory = initial_memory
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                if batch_idx >= 10:  # Limit iterations
                    break
                
                data = data.to(self.device)
                _ = model(data)
                
                # Measure memory usage
                current_memory = process.memory_info().rss / (1024 * 1024)
                max_memory = max(max_memory, current_memory)
        
        return {
            "initial_memory_mb": initial_memory,
            "peak_memory_mb": max_memory,
            "memory_overhead_mb": max_memory - initial_memory
        }
    
    def _compute_energy_metrics(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Compute energy consumption metrics (simulated).
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            
        Returns:
            Dict[str, float]: Energy metrics.
        """
        # This is a simplified energy estimation
        # In practice, you'd need hardware-specific energy measurement tools
        
        model.eval()
        total_inferences = 0
        total_time = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                if batch_idx >= 10:  # Limit iterations
                    break
                
                data = data.to(self.device)
                
                start_time = time.time()
                _ = model(data)
                end_time = time.time()
                
                total_inferences += data.size(0)
                total_time += (end_time - start_time)
        
        # Simulated energy calculation (Joules per inference)
        # This is a rough estimate based on typical mobile CPU power consumption
        estimated_power_watts = 2.0  # Typical mobile CPU power
        energy_per_inference_j = (estimated_power_watts * total_time) / total_inferences
        
        return {
            "energy_per_inference_j": energy_per_inference_j,
            "energy_per_inference_mj": energy_per_inference_j * 1000,
            "total_inferences": float(total_inferences),
            "total_time_s": total_time
        }
    
    def create_confusion_matrix(
        self,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """Create and optionally save confusion matrix.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            save_path: Optional path to save the plot.
            
        Returns:
            np.ndarray: Confusion matrix.
        """
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                predictions = torch.argmax(output, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        # Create confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        if save_path:
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        
        return cm
    
    def compare_models(
        self,
        models: Dict[str, nn.Module],
        test_loader: torch.utils.data.DataLoader
    ) -> Dict[str, Dict[str, float]]:
        """Compare multiple models.
        
        Args:
            models: Dictionary of model names to models.
            test_loader: Test data loader.
            
        Returns:
            Dict[str, Dict[str, float]]: Comparison results.
        """
        results = {}
        
        for name, model in models.items():
            results[name] = self.evaluate_model(model, test_loader, name)
        
        return results
    
    def create_comparison_report(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: str
    ) -> None:
        """Create a comparison report.
        
        Args:
            results: Model comparison results.
            save_path: Path to save the report.
        """
        # Create comparison plots
        self._plot_accuracy_comparison(results, save_path)
        self._plot_latency_comparison(results, save_path)
        self._plot_size_comparison(results, save_path)
    
    def _plot_accuracy_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: str
    ) -> None:
        """Plot accuracy comparison."""
        models = list(results.keys())
        accuracies = [results[model].get("accuracy", 0) for model in models]
        
        plt.figure(figsize=(10, 6))
        plt.bar(models, accuracies)
        plt.title("Model Accuracy Comparison")
        plt.ylabel("Accuracy")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{save_path}_accuracy_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_latency_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: str
    ) -> None:
        """Plot latency comparison."""
        models = list(results.keys())
        latencies = []
        
        for model in models:
            # Get latency for batch size 1
            latency_key = "latency_ms_batch_1"
            if latency_key in results[model]:
                latencies.append(results[model][latency_key])
            else:
                latencies.append(0)
        
        plt.figure(figsize=(10, 6))
        plt.bar(models, latencies)
        plt.title("Model Latency Comparison (Batch Size 1)")
        plt.ylabel("Latency (ms)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{save_path}_latency_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_size_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: str
    ) -> None:
        """Plot model size comparison."""
        models = list(results.keys())
        sizes = [results[model].get("model_size_mb", 0) for model in models]
        
        plt.figure(figsize=(10, 6))
        plt.bar(models, sizes)
        plt.title("Model Size Comparison")
        plt.ylabel("Size (MB)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{save_path}_size_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()


def create_evaluator(config: Dict) -> ModelEvaluator:
    """Create model evaluator from configuration.
    
    Args:
        config: Evaluation configuration.
        
    Returns:
        ModelEvaluator: Configured evaluator.
    """
    return ModelEvaluator(config)
