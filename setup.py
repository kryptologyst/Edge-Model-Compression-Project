#!/usr/bin/env python3
"""Setup script for Edge Model Compression project."""

import os
import sys
import subprocess
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🚀 Edge Model Compression Project Setup")
    print("=" * 50)
    print("DISCLAIMER: This project is for research and educational purposes only.")
    print("NOT FOR SAFETY-CRITICAL DEPLOYMENT.")
    print()
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10 or higher is required!")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detected")
    
    # Create necessary directories
    print("\n📁 Creating project directories...")
    directories = [
        "data/raw", "data/processed", "configs", "scripts", 
        "tests", "assets", "demo", "docs", "logs", 
        "checkpoints", "models", "outputs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✅ Directories created successfully!")
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    
    # Install base dependencies
    if not run_command("pip install -e .", "Installing base dependencies"):
        print("⚠️ Some dependencies may not have installed correctly.")
        print("You may need to install them manually.")
    
    # Install development dependencies
    if not run_command("pip install -e .[dev]", "Installing development dependencies"):
        print("⚠️ Development dependencies installation failed.")
        print("You can continue without them, but some features may not work.")
    
    # Setup pre-commit hooks (optional)
    if os.path.exists(".pre-commit-config.yaml"):
        print("\n🔧 Setting up pre-commit hooks...")
        if run_command("pre-commit install", "Installing pre-commit hooks"):
            print("✅ Pre-commit hooks installed!")
        else:
            print("⚠️ Pre-commit hooks installation failed. You can skip this.")
    
    # Run basic tests
    print("\n🧪 Running basic tests...")
    if run_command("python -m pytest tests/ -v", "Running test suite"):
        print("✅ All tests passed!")
    else:
        print("⚠️ Some tests failed. Check the output above for details.")
    
    # Create a simple example run
    print("\n🎯 Running simple example...")
    if run_command("python 0761.py", "Running simple compression example"):
        print("✅ Example completed successfully!")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\nNext steps:")
    print("1. Run the interactive demo: streamlit run demo/app.py")
    print("2. Train a model: python scripts/train.py --config configs/baseline.yaml")
    print("3. Compress a model: python scripts/compress.py --model-path outputs/final_model.pth")
    print("4. Evaluate models: python scripts/evaluate.py --model-paths outputs/final_model.pth outputs/compressed_model.pth")
    print("\nFor more information, see README.md")
    print("\nDISCLAIMER: This project is for research and educational purposes only.")
    print("NOT FOR SAFETY-CRITICAL DEPLOYMENT.")


if __name__ == "__main__":
    main()
