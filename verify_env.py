import torch
import torchvision
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib
from ultralytics import YOLO

print(f"PyTorch version: {torch.__version__}")
print(f"Torchvision version: {torchvision.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"Memory Allocation: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
else:
    print("WARNING: CUDA not available. Training will be VERY slow on CPU.")

print("\nAll core dependencies imported successfully!")
