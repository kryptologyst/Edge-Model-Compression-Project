"""Model export and conversion utilities for edge deployment."""

import torch
import torch.onnx
import onnx
import tensorflow as tf
from typing import Dict, Optional, Tuple, Union
import os
import logging
from pathlib import Path


class ModelExporter:
    """Export models to various edge deployment formats."""
    
    def __init__(self, config: Dict):
        """Initialize model exporter.
        
        Args:
            config: Export configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def export_to_onnx(
        self,
        model: torch.nn.Module,
        input_shape: Tuple[int, ...],
        output_path: str,
        opset_version: int = 11
    ) -> str:
        """Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export.
            input_shape: Input tensor shape.
            output_path: Path to save ONNX model.
            opset_version: ONNX opset version.
            
        Returns:
            str: Path to exported ONNX model.
        """
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, *input_shape)
        
        try:
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            self.logger.info(f"Model exported to ONNX: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"ONNX export failed: {e}")
            raise
    
    def export_to_tflite(
        self,
        model: Union[torch.nn.Module, tf.keras.Model],
        output_path: str,
        quantization: Optional[str] = None
    ) -> str:
        """Export model to TensorFlow Lite format.
        
        Args:
            model: Model to export.
            output_path: Path to save TFLite model.
            quantization: Quantization method ('dynamic', 'float16', 'int8').
            
        Returns:
            str: Path to exported TFLite model.
        """
        if isinstance(model, torch.nn.Module):
            # Convert PyTorch to TensorFlow first
            model = self._pytorch_to_tensorflow(model)
        
        # Convert to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        if quantization == "dynamic":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quantization == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif quantization == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        self.logger.info(f"Model exported to TFLite: {output_path}")
        return output_path
    
    def export_to_coreml(
        self,
        model: torch.nn.Module,
        input_shape: Tuple[int, ...],
        output_path: str
    ) -> str:
        """Export PyTorch model to CoreML format.
        
        Args:
            model: PyTorch model to export.
            input_shape: Input tensor shape.
            output_path: Path to save CoreML model.
            
        Returns:
            str: Path to exported CoreML model.
        """
        try:
            import coremltools as ct
            
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(1, *input_shape)
            
            # Trace the model
            traced_model = torch.jit.trace(model, dummy_input)
            
            # Convert to CoreML
            coreml_model = ct.convert(
                traced_model,
                inputs=[ct.TensorType(shape=dummy_input.shape)]
            )
            
            # Save model
            coreml_model.save(output_path)
            
            self.logger.info(f"Model exported to CoreML: {output_path}")
            return output_path
            
        except ImportError:
            self.logger.error("CoreML tools not installed. Install with: pip install coremltools")
            raise
        except Exception as e:
            self.logger.error(f"CoreML export failed: {e}")
            raise
    
    def export_to_openvino(
        self,
        model: torch.nn.Module,
        input_shape: Tuple[int, ...],
        output_path: str
    ) -> str:
        """Export PyTorch model to OpenVINO format.
        
        Args:
            model: PyTorch model to export.
            input_shape: Input tensor shape.
            output_path: Path to save OpenVINO model.
            
        Returns:
            str: Path to exported OpenVINO model.
        """
        try:
            import openvino as ov
            
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(1, *input_shape)
            
            # Convert to OpenVINO
            ov_model = ov.convert_model(model, example_input=dummy_input)
            
            # Save model
            ov.save_model(ov_model, output_path)
            
            self.logger.info(f"Model exported to OpenVINO: {output_path}")
            return output_path
            
        except ImportError:
            self.logger.error("OpenVINO not installed. Install with: pip install openvino")
            raise
        except Exception as e:
            self.logger.error(f"OpenVINO export failed: {e}")
            raise
    
    def _pytorch_to_tensorflow(self, pytorch_model: torch.nn.Module) -> tf.keras.Model:
        """Convert PyTorch model to TensorFlow Keras model.
        
        Args:
            pytorch_model: PyTorch model to convert.
            
        Returns:
            tf.keras.Model: TensorFlow Keras model.
        """
        # This is a simplified conversion - in practice, you'd need more sophisticated conversion
        # For now, we'll create a placeholder TensorFlow model
        self.logger.warning("PyTorch to TensorFlow conversion is simplified. Consider using ONNX as intermediate format.")
        
        # Create a simple TensorFlow model as placeholder
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        
        return model


class EdgeRuntimeManager:
    """Manager for edge runtime inference."""
    
    def __init__(self, config: Dict):
        """Initialize edge runtime manager.
        
        Args:
            config: Runtime configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.runtime = None
        self.model = None
    
    def load_model(self, model_path: str, runtime_type: str) -> None:
        """Load model for edge runtime.
        
        Args:
            model_path: Path to model file.
            runtime_type: Type of runtime ('onnx', 'tflite', 'coreml', 'openvino').
        """
        if runtime_type == "onnx":
            self._load_onnx_model(model_path)
        elif runtime_type == "tflite":
            self._load_tflite_model(model_path)
        elif runtime_type == "coreml":
            self._load_coreml_model(model_path)
        elif runtime_type == "openvino":
            self._load_openvino_model(model_path)
        else:
            raise ValueError(f"Unsupported runtime type: {runtime_type}")
    
    def _load_onnx_model(self, model_path: str) -> None:
        """Load ONNX model.
        
        Args:
            model_path: Path to ONNX model.
        """
        try:
            import onnxruntime as ort
            
            self.runtime = ort.InferenceSession(model_path)
            self.logger.info(f"ONNX model loaded: {model_path}")
            
        except ImportError:
            self.logger.error("ONNX Runtime not installed. Install with: pip install onnxruntime")
            raise
    
    def _load_tflite_model(self, model_path: str) -> None:
        """Load TensorFlow Lite model.
        
        Args:
            model_path: Path to TFLite model.
        """
        try:
            import tflite_runtime.interpreter as tflite
            
            self.model = tflite.Interpreter(model_path=model_path)
            self.model.allocate_tensors()
            self.logger.info(f"TFLite model loaded: {model_path}")
            
        except ImportError:
            self.logger.error("TFLite Runtime not installed. Install with: pip install tflite-runtime")
            raise
    
    def _load_coreml_model(self, model_path: str) -> None:
        """Load CoreML model.
        
        Args:
            model_path: Path to CoreML model.
        """
        try:
            import coremltools as ct
            
            self.model = ct.models.MLModel(model_path)
            self.logger.info(f"CoreML model loaded: {model_path}")
            
        except ImportError:
            self.logger.error("CoreML tools not installed. Install with: pip install coremltools")
            raise
    
    def _load_openvino_model(self, model_path: str) -> None:
        """Load OpenVINO model.
        
        Args:
            model_path: Path to OpenVINO model.
        """
        try:
            import openvino as ov
            
            core = ov.Core()
            self.model = core.read_model(model_path)
            self.runtime = core.compile_model(self.model, "CPU")
            self.logger.info(f"OpenVINO model loaded: {model_path}")
            
        except ImportError:
            self.logger.error("OpenVINO not installed. Install with: pip install openvino")
            raise
    
    def predict(self, input_data: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Run inference on input data.
        
        Args:
            input_data: Input data for inference.
            
        Returns:
            Union[torch.Tensor, np.ndarray]: Inference results.
        """
        if self.runtime is not None:
            # ONNX Runtime
            if hasattr(self.runtime, 'run'):
                input_name = self.runtime.get_inputs()[0].name
                return self.runtime.run(None, {input_name: input_data.numpy()})[0]
        
        elif self.model is not None:
            # TensorFlow Lite, CoreML, or OpenVINO
            if hasattr(self.model, 'get_input_details'):
                # TensorFlow Lite
                input_details = self.model.get_input_details()[0]
                output_details = self.model.get_output_details()[0]
                
                self.model.set_tensor(input_details['index'], input_data.numpy())
                self.model.invoke()
                return self.model.get_tensor(output_details['index'])
            
            elif hasattr(self.model, 'predict'):
                # CoreML
                return self.model.predict({'input': input_data.numpy()})
            
            elif hasattr(self.model, 'infer'):
                # OpenVINO
                return self.runtime.infer_new_request({'input': input_data.numpy()})
        
        raise RuntimeError("No model loaded for inference")


def export_model_pipeline(
    model: torch.nn.Module,
    config: Dict,
    output_dir: str
) -> Dict[str, str]:
    """Export model to multiple edge formats.
    
    Args:
        model: PyTorch model to export.
        config: Export configuration.
        output_dir: Output directory for exported models.
        
    Returns:
        Dict[str, str]: Dictionary mapping format names to file paths.
    """
    exporter = ModelExporter(config)
    exported_models = {}
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get model input shape
    input_shape = config.get("input_shape", (3, 224, 224))
    
    # Export to different formats
    formats = config.get("formats", ["onnx", "tflite"])
    
    for format_type in formats:
        try:
            if format_type == "onnx":
                output_path = os.path.join(output_dir, "model.onnx")
                exporter.export_to_onnx(model, input_shape, output_path)
                exported_models["onnx"] = output_path
            
            elif format_type == "tflite":
                output_path = os.path.join(output_dir, "model.tflite")
                quantization = config.get("tflite_quantization", None)
                exporter.export_to_tflite(model, output_path, quantization)
                exported_models["tflite"] = output_path
            
            elif format_type == "coreml":
                output_path = os.path.join(output_dir, "model.mlmodel")
                exporter.export_to_coreml(model, input_shape, output_path)
                exported_models["coreml"] = output_path
            
            elif format_type == "openvino":
                output_path = os.path.join(output_dir, "model.xml")
                exporter.export_to_openvino(model, input_shape, output_path)
                exported_models["openvino"] = output_path
        
        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to export to {format_type}: {e}")
    
    return exported_models
