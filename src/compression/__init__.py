"""Model compression techniques implementation."""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from torch.quantization import quantize_dynamic, quantize_static
import torch.quantization as quantization
from torch.jit import ScriptModule


class QuantizationManager:
    """Manager for quantization techniques."""
    
    def __init__(self, config: Dict):
        """Initialize quantization manager.
        
        Args:
            config: Quantization configuration.
        """
        self.config = config
        self.method = config.get("method", "ptq")
        self.bits = config.get("bits", 8)
        self.calibration_data = None
    
    def set_calibration_data(self, data_loader) -> None:
        """Set calibration data for quantization.
        
        Args:
            data_loader: Data loader for calibration.
        """
        self.calibration_data = data_loader
    
    def quantize_model(self, model: nn.Module) -> nn.Module:
        """Quantize a model based on configuration.
        
        Args:
            model: Model to quantize.
            
        Returns:
            nn.Module: Quantized model.
        """
        if self.method == "ptq":
            return self._post_training_quantization(model)
        elif self.method == "qat":
            return self._quantization_aware_training(model)
        elif self.method == "dynamic":
            return self._dynamic_quantization(model)
        else:
            raise ValueError(f"Unsupported quantization method: {self.method}")
    
    def _post_training_quantization(self, model: nn.Module) -> nn.Module:
        """Apply post-training quantization.
        
        Args:
            model: Model to quantize.
            
        Returns:
            nn.Module: Quantized model.
        """
        model.eval()
        
        # Set quantization configuration
        if self.bits == 8:
            qconfig = quantization.get_default_qconfig('fbgemm')
        elif self.bits == 16:
            qconfig = quantization.get_default_qconfig('fbgemm')
        else:
            raise ValueError(f"Unsupported bit width: {self.bits}")
        
        # Prepare model for quantization
        model.qconfig = qconfig
        quantization.prepare(model, inplace=True)
        
        # Calibrate model
        if self.calibration_data is not None:
            self._calibrate_model(model)
        
        # Convert to quantized model
        quantized_model = quantization.convert(model, inplace=False)
        
        return quantized_model
    
    def _quantization_aware_training(self, model: nn.Module) -> nn.Module:
        """Prepare model for quantization-aware training.
        
        Args:
            model: Model to prepare.
            
        Returns:
            nn.Module: Model prepared for QAT.
        """
        model.train()
        
        # Set quantization configuration
        qconfig = quantization.get_default_qat_qconfig('fbgemm')
        model.qconfig = qconfig
        
        # Prepare model for QAT
        quantization.prepare_qat(model, inplace=True)
        
        return model
    
    def _dynamic_quantization(self, model: nn.Module) -> nn.Module:
        """Apply dynamic quantization.
        
        Args:
            model: Model to quantize.
            
        Returns:
            nn.Module: Dynamically quantized model.
        """
        if self.bits == 8:
            return quantize_dynamic(model, {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.qint8)
        elif self.bits == 16:
            return quantize_dynamic(model, {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.float16)
        else:
            raise ValueError(f"Unsupported bit width for dynamic quantization: {self.bits}")
    
    def _calibrate_model(self, model: nn.Module) -> None:
        """Calibrate model with calibration data.
        
        Args:
            model: Model to calibrate.
        """
        model.eval()
        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(self.calibration_data):
                if batch_idx >= 100:  # Limit calibration samples
                    break
                model(data)


class PruningManager:
    """Manager for pruning techniques."""
    
    def __init__(self, config: Dict):
        """Initialize pruning manager.
        
        Args:
            config: Pruning configuration.
        """
        self.config = config
        self.method = config.get("method", "magnitude")
        self.sparsity = config.get("sparsity", 0.5)
        self.global_pruning = config.get("global_pruning", True)
    
    def prune_model(self, model: nn.Module) -> nn.Module:
        """Prune a model based on configuration.
        
        Args:
            model: Model to prune.
            
        Returns:
            nn.Module: Pruned model.
        """
        if self.method == "magnitude":
            return self._magnitude_pruning(model)
        elif self.method == "structured":
            return self._structured_pruning(model)
        elif self.method == "random":
            return self._random_pruning(model)
        else:
            raise ValueError(f"Unsupported pruning method: {self.method}")
    
    def _magnitude_pruning(self, model: nn.Module) -> nn.Module:
        """Apply magnitude-based pruning.
        
        Args:
            model: Model to prune.
            
        Returns:
            nn.Module: Pruned model.
        """
        parameters_to_prune = []
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                parameters_to_prune.append((module, 'weight'))
        
        if self.global_pruning:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=self.sparsity,
            )
        else:
            for module, param_name in parameters_to_prune:
                prune.l1_unstructured(module, param_name, amount=self.sparsity)
        
        return model
    
    def _structured_pruning(self, model: nn.Module) -> nn.Module:
        """Apply structured pruning.
        
        Args:
            model: Model to prune.
            
        Returns:
            nn.Module: Pruned model.
        """
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                prune.ln_structured(
                    module, 
                    name='weight', 
                    amount=self.sparsity, 
                    n=2, 
                    dim=0
                )
            elif isinstance(module, nn.Linear):
                prune.ln_structured(
                    module, 
                    name='weight', 
                    amount=self.sparsity, 
                    n=2, 
                    dim=0
                )
        
        return model
    
    def _random_pruning(self, model: nn.Module) -> nn.Module:
        """Apply random pruning.
        
        Args:
            model: Model to prune.
            
        Returns:
            nn.Module: Pruned model.
        """
        parameters_to_prune = []
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                parameters_to_prune.append((module, 'weight'))
        
        if self.global_pruning:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.RandomUnstructured,
                amount=self.sparsity,
            )
        else:
            for module, param_name in parameters_to_prune:
                prune.random_unstructured(module, param_name, amount=self.sparsity)
        
        return model
    
    def remove_pruning(self, model: nn.Module) -> nn.Module:
        """Remove pruning masks from model.
        
        Args:
            model: Model with pruning masks.
            
        Returns:
            nn.Module: Model with pruning masks removed.
        """
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                try:
                    prune.remove(module, 'weight')
                except ValueError:
                    pass  # Module not pruned
        
        return model


class KnowledgeDistillation:
    """Knowledge distillation implementation."""
    
    def __init__(self, config: Dict):
        """Initialize knowledge distillation.
        
        Args:
            config: Distillation configuration.
        """
        self.config = config
        self.temperature = config.get("temperature", 3.0)
        self.alpha = config.get("alpha", 0.7)
        self.loss_type = config.get("loss_type", "kl_divergence")
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: Optional[float] = None
    ) -> torch.Tensor:
        """Compute distillation loss.
        
        Args:
            student_logits: Student model logits.
            teacher_logits: Teacher model logits.
            labels: Ground truth labels.
            temperature: Distillation temperature.
            
        Returns:
            torch.Tensor: Distillation loss.
        """
        if temperature is None:
            temperature = self.temperature
        
        # Soft targets from teacher
        teacher_soft = F.softmax(teacher_logits / temperature, dim=1)
        student_log_soft = F.log_softmax(student_logits / temperature, dim=1)
        
        # Distillation loss
        if self.loss_type == "kl_divergence":
            distillation_loss = F.kl_div(
                student_log_soft, teacher_soft, reduction='batchmean'
            ) * (temperature ** 2)
        elif self.loss_type == "mse":
            distillation_loss = F.mse_loss(student_logits, teacher_logits)
        else:
            raise ValueError(f"Unsupported loss type: {self.loss_type}")
        
        # Hard targets
        hard_loss = F.cross_entropy(student_logits, labels)
        
        # Combined loss
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_loss
        
        return total_loss


class ModelCompressor:
    """Main model compression manager."""
    
    def __init__(self, config: Dict):
        """Initialize model compressor.
        
        Args:
            config: Compression configuration.
        """
        self.config = config
        self.quantization_manager = None
        self.pruning_manager = None
        self.distillation = None
        
        # Initialize compression techniques
        if config.get("quantization", {}).get("enabled", False):
            self.quantization_manager = QuantizationManager(
                config["quantization"]
            )
        
        if config.get("pruning", {}).get("enabled", False):
            self.pruning_manager = PruningManager(config["pruning"])
        
        if config.get("distillation", {}).get("enabled", False):
            self.distillation = KnowledgeDistillation(config["distillation"])
    
    def compress_model(self, model: nn.Module) -> nn.Module:
        """Apply compression techniques to model.
        
        Args:
            model: Model to compress.
            
        Returns:
            nn.Module: Compressed model.
        """
        compressed_model = model
        
        # Apply pruning first
        if self.pruning_manager is not None:
            compressed_model = self.pruning_manager.prune_model(compressed_model)
        
        # Apply quantization
        if self.quantization_manager is not None:
            compressed_model = self.quantization_manager.quantize_model(compressed_model)
        
        return compressed_model
    
    def get_compression_stats(self, original_model: nn.Module, compressed_model: nn.Module) -> Dict:
        """Get compression statistics.
        
        Args:
            original_model: Original model.
            compressed_model: Compressed model.
            
        Returns:
            Dict: Compression statistics.
        """
        original_params = sum(p.numel() for p in original_model.parameters())
        compressed_params = sum(p.numel() for p in compressed_model.parameters())
        
        original_size = sum(p.numel() * p.element_size() for p in original_model.parameters())
        compressed_size = sum(p.numel() * p.element_size() for p in compressed_model.parameters())
        
        return {
            "original_parameters": original_params,
            "compressed_parameters": compressed_params,
            "parameter_reduction": (original_params - compressed_params) / original_params,
            "original_size_mb": original_size / (1024 * 1024),
            "compressed_size_mb": compressed_size / (1024 * 1024),
            "size_reduction": (original_size - compressed_size) / original_size,
            "compression_ratio": original_size / compressed_size
        }
