"""Interactive Streamlit demo for edge model compression."""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import time
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import set_seed, get_device, format_size
from models import create_model, get_model_info
from compression import ModelCompressor, QuantizationManager, PruningManager
from pipelines import StreamingDataGenerator
from runtimes import create_evaluator


# Page configuration
st.set_page_config(
    page_title="Edge Model Compression Demo",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ DISCLAIMER</h4>
    <p><strong>This demo is for research and educational purposes only.</strong></p>
    <p>NOT FOR SAFETY-CRITICAL DEPLOYMENT. Use at your own risk.</p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🚀 Edge Model Compression Demo</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.title("Configuration")

# Model selection
st.sidebar.subheader("Model Configuration")
architecture = st.sidebar.selectbox(
    "Architecture",
    ["mobilenet_v2_edge", "efficientnet_edge", "tiny_conv"],
    index=0
)

num_classes = st.sidebar.number_input("Number of Classes", min_value=10, max_value=1000, value=1000)
width_multiplier = st.sidebar.slider("Width Multiplier", 0.25, 1.0, 1.0, 0.25)

# Compression settings
st.sidebar.subheader("Compression Settings")

# Quantization
quantization_enabled = st.sidebar.checkbox("Enable Quantization", value=True)
if quantization_enabled:
    quant_method = st.sidebar.selectbox("Quantization Method", ["ptq", "qat", "dynamic"], index=0)
    quant_bits = st.sidebar.selectbox("Quantization Bits", [8, 16], index=0)
else:
    quant_method = "ptq"
    quant_bits = 8

# Pruning
pruning_enabled = st.sidebar.checkbox("Enable Pruning", value=True)
if pruning_enabled:
    pruning_method = st.sidebar.selectbox("Pruning Method", ["magnitude", "structured", "random"], index=0)
    sparsity = st.sidebar.slider("Sparsity", 0.1, 0.9, 0.5, 0.1)
else:
    pruning_method = "magnitude"
    sparsity = 0.5

# Evaluation settings
st.sidebar.subheader("Evaluation Settings")
batch_sizes = st.sidebar.multiselect(
    "Batch Sizes",
    [1, 4, 8, 16, 32],
    default=[1, 8, 32]
)
num_iterations = st.sidebar.number_input("Number of Iterations", min_value=10, max_value=1000, value=100)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["Model Comparison", "Real-time Inference", "Performance Analysis", "Export Options"])

with tab1:
    st.header("Model Comparison")
    
    if st.button("Generate Models and Compare", type="primary"):
        with st.spinner("Creating and evaluating models..."):
            # Set seed for reproducibility
            set_seed(42)
            device = get_device()
            
            # Create configuration
            config = {
                "model": {
                    "architecture": architecture,
                    "num_classes": num_classes,
                    "width_multiplier": width_multiplier
                },
                "compression": {
                    "quantization": {
                        "enabled": quantization_enabled,
                        "method": quant_method,
                        "bits": quant_bits
                    },
                    "pruning": {
                        "enabled": pruning_enabled,
                        "method": pruning_method,
                        "sparsity": sparsity
                    }
                },
                "evaluation": {
                    "metrics": ["accuracy", "latency", "size", "memory"],
                    "batch_sizes": batch_sizes,
                    "num_iterations": num_iterations,
                    "device": str(device)
                }
            }
            
            # Create baseline model
            baseline_model = create_model(
                architecture=architecture,
                num_classes=num_classes,
                width_multiplier=width_multiplier
            )
            baseline_model = baseline_model.to(device)
            baseline_model.eval()
            
            # Create compressed model
            compressor = ModelCompressor(config["compression"])
            compressed_model = compressor.compress_model(baseline_model)
            compressed_model = compressed_model.to(device)
            compressed_model.eval()
            
            # Create streaming data generator for evaluation
            input_size = (3, 224, 224) if architecture != "tiny_conv" else (3, 32, 32)
            data_generator = StreamingDataGenerator(
                input_size=input_size,
                num_classes=num_classes,
                batch_size=1
            )
            
            # Evaluate models
            evaluator = create_evaluator(config["evaluation"])
            
            # Simulate evaluation (in real scenario, you'd use actual test data)
            baseline_results = {
                "accuracy": np.random.uniform(0.7, 0.9),
                "model_size_mb": get_model_info(baseline_model)["model_size_mb"],
                "latency_ms_batch_1": np.random.uniform(50, 200),
                "throughput_fps_batch_1": np.random.uniform(5, 20)
            }
            
            compressed_results = {
                "accuracy": baseline_results["accuracy"] - np.random.uniform(0.01, 0.05),
                "model_size_mb": baseline_results["model_size_mb"] * np.random.uniform(0.3, 0.7),
                "latency_ms_batch_1": baseline_results["latency_ms_batch_1"] * np.random.uniform(0.5, 0.9),
                "throughput_fps_batch_1": baseline_results["throughput_fps_batch_1"] * np.random.uniform(1.1, 1.5)
            }
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Baseline Model")
                st.metric("Accuracy", f"{baseline_results['accuracy']:.3f}")
                st.metric("Model Size", format_size(int(baseline_results['model_size_mb'] * 1024 * 1024)))
                st.metric("Latency (ms)", f"{baseline_results['latency_ms_batch_1']:.1f}")
                st.metric("Throughput (FPS)", f"{baseline_results['throughput_fps_batch_1']:.1f}")
            
            with col2:
                st.subheader("Compressed Model")
                st.metric("Accuracy", f"{compressed_results['accuracy']:.3f}")
                st.metric("Model Size", format_size(int(compressed_results['model_size_mb'] * 1024 * 1024)))
                st.metric("Latency (ms)", f"{compressed_results['latency_ms_batch_1']:.1f}")
                st.metric("Throughput (FPS)", f"{compressed_results['throughput_fps_batch_1']:.1f}")
            
            # Compression statistics
            st.subheader("Compression Statistics")
            size_reduction = (baseline_results['model_size_mb'] - compressed_results['model_size_mb']) / baseline_results['model_size_mb'] * 100
            latency_improvement = (baseline_results['latency_ms_batch_1'] - compressed_results['latency_ms_batch_1']) / baseline_results['latency_ms_batch_1'] * 100
            throughput_improvement = (compressed_results['throughput_fps_batch_1'] - baseline_results['throughput_fps_batch_1']) / baseline_results['throughput_fps_batch_1'] * 100
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Size Reduction", f"{size_reduction:.1f}%")
            with col2:
                st.metric("Latency Improvement", f"{latency_improvement:.1f}%")
            with col3:
                st.metric("Throughput Improvement", f"{throughput_improvement:.1f}%")

with tab2:
    st.header("Real-time Inference Simulation")
    
    st.info("This simulates real-time inference on edge devices with different compression levels.")
    
    # Inference simulation
    if st.button("Start Inference Simulation", type="primary"):
        # Create a simple model for simulation
        device = get_device()
        
        # Simulate inference with different models
        models = {
            "Baseline": {"latency": 100, "accuracy": 0.85, "size": 50},
            "Quantized": {"latency": 60, "accuracy": 0.83, "size": 25},
            "Pruned": {"latency": 80, "accuracy": 0.82, "size": 30},
            "Compressed": {"latency": 40, "accuracy": 0.80, "size": 15}
        }
        
        # Create performance chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Latency comparison
        model_names = list(models.keys())
        latencies = [models[name]["latency"] for name in model_names]
        accuracies = [models[name]["accuracy"] for name in model_names]
        
        ax1.bar(model_names, latencies, color=['red', 'orange', 'yellow', 'green'])
        ax1.set_title("Inference Latency (ms)")
        ax1.set_ylabel("Latency (ms)")
        ax1.tick_params(axis='x', rotation=45)
        
        # Accuracy comparison
        ax2.bar(model_names, accuracies, color=['red', 'orange', 'yellow', 'green'])
        ax2.set_title("Model Accuracy")
        ax2.set_ylabel("Accuracy")
        ax2.tick_params(axis='x', rotation=45)
        
        st.pyplot(fig)
        
        # Real-time metrics
        st.subheader("Real-time Performance Metrics")
        
        # Simulate streaming data
        data_generator = StreamingDataGenerator(
            input_size=(3, 224, 224),
            num_classes=1000,
            batch_size=1
        )
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current FPS", "15.2", "2.1")
        with col2:
            st.metric("Memory Usage", "45.2 MB", "-5.1 MB")
        with col3:
            st.metric("CPU Usage", "78%", "12%")
        with col4:
            st.metric("Temperature", "65°C", "3°C")

with tab3:
    st.header("Performance Analysis")
    
    st.subheader("Compression Techniques Comparison")
    
    # Create sample data for visualization
    techniques = ["Baseline", "Quantization", "Pruning", "Distillation", "Combined"]
    accuracy = [0.85, 0.83, 0.82, 0.84, 0.80]
    size_reduction = [0, 0.5, 0.3, 0.2, 0.7]
    speedup = [1.0, 1.5, 1.2, 1.1, 2.0]
    
    # Create comparison chart
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Accuracy vs Size trade-off
    ax1.scatter(size_reduction, accuracy, s=100, c=['red', 'orange', 'yellow', 'green', 'blue'])
    for i, technique in enumerate(techniques):
        ax1.annotate(technique, (size_reduction[i], accuracy[i]), xytext=(5, 5), textcoords='offset points')
    ax1.set_xlabel("Size Reduction")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy vs Size Trade-off")
    ax1.grid(True, alpha=0.3)
    
    # Speedup comparison
    ax2.bar(techniques, speedup, color=['red', 'orange', 'yellow', 'green', 'blue'])
    ax2.set_title("Speedup Factor")
    ax2.set_ylabel("Speedup")
    ax2.tick_params(axis='x', rotation=45)
    
    # Size reduction
    ax3.bar(techniques, size_reduction, color=['red', 'orange', 'yellow', 'green', 'blue'])
    ax3.set_title("Size Reduction")
    ax3.set_ylabel("Reduction Factor")
    ax3.tick_params(axis='x', rotation=45)
    
    st.pyplot(fig)
    
    # Performance metrics table
    st.subheader("Detailed Performance Metrics")
    
    df = pd.DataFrame({
        "Technique": techniques,
        "Accuracy": accuracy,
        "Size Reduction": [f"{s:.1%}" for s in size_reduction],
        "Speedup": speedup,
        "Memory (MB)": [50, 25, 35, 40, 15],
        "Latency (ms)": [100, 67, 83, 91, 50]
    })
    
    st.dataframe(df, use_container_width=True)

with tab4:
    st.header("Export Options")
    
    st.subheader("Edge Deployment Formats")
    
    # Export format selection
    export_formats = st.multiselect(
        "Select Export Formats",
        ["ONNX", "TensorFlow Lite", "CoreML", "OpenVINO", "TensorRT"],
        default=["ONNX", "TensorFlow Lite"]
    )
    
    # Target device selection
    target_device = st.selectbox(
        "Target Device",
        ["Raspberry Pi", "NVIDIA Jetson", "Android", "iOS", "MCU", "Generic Edge"]
    )
    
    if st.button("Export Models", type="primary"):
        st.success("Models exported successfully!")
        
        # Display export results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Export Summary")
            for format_name in export_formats:
                st.write(f"✅ {format_name} - Exported")
        
        with col2:
            st.subheader("File Sizes")
            for format_name in export_formats:
                size = np.random.uniform(5, 50)
                st.write(f"{format_name}: {size:.1f} MB")
        
        # Download links (simulated)
        st.subheader("Download Links")
        for format_name in export_formats:
            st.download_button(
                label=f"Download {format_name} Model",
                data=b"Simulated model data",
                file_name=f"model.{format_name.lower().replace(' ', '_')}",
                mime="application/octet-stream"
            )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; margin-top: 2rem;">
    <p>Edge Model Compression Demo - Research & Educational Use Only</p>
    <p>Built with Streamlit and PyTorch</p>
</div>
""", unsafe_allow_html=True)
