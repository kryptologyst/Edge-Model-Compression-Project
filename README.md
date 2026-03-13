# Edge Model Compression Project

**DISCLAIMER: This project is for research and educational purposes only. NOT FOR SAFETY-CRITICAL DEPLOYMENT.**

## Overview

This project demonstrates modern model compression techniques for edge devices, focusing on quantization, pruning, and knowledge distillation to optimize neural networks for deployment on resource-constrained hardware.

## Features

- **Multiple Compression Techniques**: Post-training quantization (PTQ), quantization-aware training (QAT), magnitude pruning, structured pruning, and knowledge distillation
- **Multi-Framework Support**: PyTorch, TensorFlow, ONNX, TensorFlow Lite, OpenVINO, CoreML
- **Edge Deployment**: Support for Raspberry Pi, Jetson, Android, iOS, and MCU targets
- **Comprehensive Evaluation**: Accuracy and efficiency metrics with performance benchmarking
- **Interactive Demo**: Streamlit-based demo for real-time model comparison
- **Synthetic Data**: Built-in data generation for testing and demonstration

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Edge-Model-Compression-Project.git
cd Edge-Model-Compression-Project

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"

# For Jetson deployment
pip install -e ".[jetson]"
```

### Basic Usage

```bash
# Train a baseline model
python scripts/train.py --config configs/baseline.yaml

# Apply compression techniques
python scripts/compress.py --config configs/compression.yaml

# Evaluate models
python scripts/evaluate.py --config configs/evaluation.yaml

# Run interactive demo
streamlit run demo/app.py
```

## Project Structure

```
├── src/                    # Source code
│   ├── models/            # Model definitions and architectures
│   ├── compression/       # Compression techniques implementation
│   ├── export/            # Model export and conversion utilities
│   ├── runtimes/          # Edge runtime implementations
│   ├── pipelines/         # Data processing pipelines
│   ├── comms/             # Communication protocols (MQTT, etc.)
│   └── utils/             # Utility functions
├── configs/               # Configuration files
├── data/                  # Data storage (raw/processed)
├── scripts/               # Training and evaluation scripts
├── tests/                 # Test suite
├── assets/                # Generated artifacts and visualizations
├── demo/                  # Interactive demo application
└── docs/                  # Documentation
```

## Compression Techniques

### Quantization
- **Post-Training Quantization (PTQ)**: Dynamic range, static range, and float16 quantization
- **Quantization-Aware Training (QAT)**: Per-tensor and per-channel quantization with calibration

### Pruning
- **Magnitude Pruning**: Unstructured weight pruning
- **Structured Pruning**: Channel and filter pruning
- **Iterative Pruning**: Gradual sparsity increase with fine-tuning

### Knowledge Distillation
- **Feature Distillation**: Intermediate layer matching
- **Logit Distillation**: Output probability matching
- **Attention Distillation**: Attention map transfer

## Supported Targets

| Platform | Framework | Status |
|----------|-----------|--------|
| Raspberry Pi | TensorFlow Lite, ONNX Runtime | ✅ |
| NVIDIA Jetson | TensorRT, TensorFlow Lite | ✅ |
| Android | TensorFlow Lite | ✅ |
| iOS | CoreML | ✅ |
| MCU | TensorFlow Lite Micro | 🚧 |

## Evaluation Metrics

### Accuracy Metrics
- Top-1/Top-5 Accuracy
- F1-Score, Precision, Recall
- Mean Average Precision (mAP)
- Mean Intersection over Union (mIoU)

### Efficiency Metrics
- Model Size (MB)
- Inference Latency (ms)
- Throughput (FPS)
- Memory Usage (MB)
- Energy Consumption (J/inference)

## Configuration

The project uses YAML configuration files for easy customization:

```yaml
# configs/compression.yaml
model:
  architecture: "mobilenet_v2"
  input_size: [224, 224, 3]
  num_classes: 1000

compression:
  quantization:
    enabled: true
    method: "qat"
    bits: 8
  
  pruning:
    enabled: true
    method: "magnitude"
    sparsity: 0.5
  
  distillation:
    enabled: false
    teacher_model: "resnet50"

evaluation:
  metrics: ["accuracy", "latency", "size"]
  batch_sizes: [1, 8, 32]
```

## Demo Application

The interactive demo provides:
- Real-time model comparison
- Performance visualization
- Compression technique exploration
- Edge device simulation

```bash
streamlit run demo/app.py
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test categories
pytest tests/test_compression.py
pytest tests/test_export.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Limitations

- This project is for research and educational purposes only
- Not suitable for safety-critical applications
- Performance may vary across different hardware configurations
- Synthetic data is used for demonstration purposes

## Citation

If you use this project in your research, please cite:

```bibtex
@software{edge_model_compression,
  title={Edge Model Compression},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Edge-Model-Compression-Project}
}
```
# Edge-Model-Compression-Project
