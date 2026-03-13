#!/usr/bin/env python3
"""
Project 761: Model Compression for Edge Devices - Simple Example

This is a simplified example demonstrating the basic concepts of model compression.
For the full implementation, see the modernized project structure in the src/ directory.

DISCLAIMER: This example is for educational purposes only. NOT FOR SAFETY-CRITICAL DEPLOYMENT.
"""

import tensorflow as tf
import numpy as np
import os

def main():
    """Simple model compression example."""
    print("Project 761: Model Compression for Edge Devices")
    print("=" * 50)
    print("DISCLAIMER: Educational use only. NOT FOR SAFETY-CRITICAL DEPLOYMENT.")
    print()
    
    # Load a pre-trained MobileNetV2 model for demonstration
    print("Loading MobileNetV2 model...")
    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet", 
        input_shape=(224, 224, 3), 
        include_top=True
    )
    
    # Save the original model
    os.makedirs("models", exist_ok=True)
    base_model.save("models/mobilenetv2_full.h5")
    print("✅ Original model saved!")
    
    # Quantization with TensorFlow Lite
    print("\nApplying quantization...")
    converter = tf.lite.TFLiteConverter.from_keras_model(base_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_quant_model = converter.convert()
    
    with open("models/mobilenetv2_quant.tflite", "wb") as f:
        f.write(tflite_quant_model)
    
    print("✅ Quantized model saved!")
    
    # Model Pruning (simplified)
    print("\nApplying pruning...")
    try:
        from tensorflow_model_optimization.sparsity import keras as sparsity
        
        pruning_params = {
            'pruning_schedule': sparsity.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=0.5,
                begin_step=0,
                end_step=1000
            )
        }
        
        pruned_model = sparsity.prune_low_magnitude(base_model, **pruning_params)
        pruned_model.compile(
            optimizer='adam', 
            loss='categorical_crossentropy', 
            metrics=['accuracy']
        )
        
        final_model = sparsity.strip_pruning(pruned_model)
        final_model.save("models/mobilenetv2_pruned.h5")
        
        print("✅ Pruned model saved!")
        
    except ImportError:
        print("⚠️ TensorFlow Model Optimization Toolkit not available. Skipping pruning.")
    
    # Compare model sizes
    print("\nModel Size Comparison:")
    print("-" * 30)
    
    try:
        original_size = os.path.getsize("models/mobilenetv2_full.h5") / 1e6
        quant_size = os.path.getsize("models/mobilenetv2_quant.tflite") / 1e6
        
        print(f"Original model size: {original_size:.2f} MB")
        print(f"Quantized model size: {quant_size:.2f} MB")
        print(f"Size reduction: {((original_size - quant_size) / original_size * 100):.1f}%")
        
        if os.path.exists("models/mobilenetv2_pruned.h5"):
            pruned_size = os.path.getsize("models/mobilenetv2_pruned.h5") / 1e6
            print(f"Pruned model size: {pruned_size:.2f} MB")
            print(f"Pruning reduction: {((original_size - pruned_size) / original_size * 100):.1f}%")
    
    except FileNotFoundError as e:
        print(f"⚠️ Could not find model file: {e}")
    
    print("\n" + "=" * 50)
    print("For the complete modernized implementation, see:")
    print("- src/ directory for the full codebase")
    print("- scripts/ directory for training and evaluation")
    print("- demo/ directory for interactive demo")
    print("- README.md for detailed documentation")
    print("\nTo run the full demo: streamlit run demo/app.py")


if __name__ == "__main__":
    main()

