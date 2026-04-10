import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

# ============================================================================
# Model Architecture (LegacyHead for 10-class model)
# ============================================================================

class LegacyHead(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 128, 7, padding=3), nn.BatchNorm2d(128), nn.ReLU())
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, 7, padding=3, groups=128), nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.classifier(self.block(self.stem(x)))

# ============================================================================
# Mapping (Raw values from test masks to 0-9)
# ============================================================================

value_map = {
    100: 0,      # Trees
    200: 1,      # Lush Bushes
    300: 2,      # Dry Grass
    500: 3,      # Dry Bushes
    550: 4,      # Ground Clutter
    600: 5,      # Flowers
    710: 6,      # Logs (typo in WA mapping but usually 700/710)
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}

CLASS_NAMES = [
    'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes', 'Ground Clutter',
    'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

COLOR_PALETTE = [
    [34, 139, 34], [0, 255, 0], [210, 180, 140], [139, 90, 43], [128, 128, 0],
    [255, 105, 180], [139, 69, 19], [128, 128, 128], [160, 82, 45], [135, 206, 235]
]

# ============================================================================
# Evaluation
# ============================================================================

def compute_iou(pred, target, num_classes=10):
    intersection = np.zeros(num_classes)
    union = np.zeros(num_classes)
    
    for cls in range(num_classes):
        pred_mask = (pred == cls)
        target_mask = (target == cls)
        intersection[cls] = np.logical_and(pred_mask, target_mask).sum()
        union[cls] = np.logical_or(pred_mask, target_mask).sum()
        
    return intersection, union

def run_evaluation():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting evaluation on {DEVICE}...")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = r"c:\Users\hp\Downloads\yolo\Offroad_Segmentation_testImages\Offroad_Segmentation_testImages"
    images_dir = os.path.join(test_dir, "Color_Images")
    masks_dir = os.path.join(test_dir, "Segmentation")
    model_path = os.path.join(script_dir, "segmentation_head.pth")
    
    # Load Models
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14").eval().to(DEVICE)
    model = LegacyHead(384, 10, 476 // 14, 266 // 14)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE), strict=False)
    model.eval().to(DEVICE)
    
    transform = transforms.Compose([
        transforms.Resize((266, 476)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
    total_intersection = np.zeros(10)
    total_union = np.zeros(10)
    total_pixel_acc = 0
    total_pixels = 0
    
    print(f"Evaluating {len(image_files)} test images...")
    
    for img_name in tqdm(image_files):
        img_path = os.path.join(images_dir, img_name)
        mask_path = os.path.join(masks_dir, img_name)
        
        # Original Image
        img_pil = Image.open(img_path).convert("RGB")
        target_pil = Image.open(mask_path)
        
        # Resize target to match inference
        target_np = np.array(target_pil.resize((476, 266), Image.NEAREST))
        
        # Map values
        target_mapped = np.zeros_like(target_np, dtype=np.uint8) + 255 # Default ignore
        for val, idx in value_map.items():
            target_mapped[target_np == val] = idx
            
        # Inference
        input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
            logits = model(feats)
            outputs = F.interpolate(logits, size=(266, 476), mode='bilinear', align_corners=False)
            pred = torch.argmax(outputs[0], dim=0).cpu().numpy().astype(np.uint8)
            
        # Accuracy & IoU (ignoring 255)
        valid = (target_mapped != 255)
        if valid.sum() > 0:
            total_pixel_acc += (pred[valid] == target_mapped[valid]).sum()
            total_pixels += valid.sum()
            
            intersection, union = compute_iou(pred[valid], target_mapped[valid])
            total_intersection += intersection
            total_union += union
            
    # Final Metrics
    per_class_iou = total_intersection / (total_union + 1e-10)
    miou = np.nanmean(per_class_iou)
    pixel_acc = total_pixel_acc / (total_pixels + 1e-10)
    
    # Save Results
    results_path = os.path.join(script_dir, "final_test_results.txt")
    with open(results_path, "w") as f:
        f.write("FINAL TEST EVALUATION REPORT\n")
        f.write("=" * 40 + "\n")
        f.write(f"dataset: Offroad_Segmentation_testImages\n")
        f.write(f"Mean IoU (mIoU): {miou:.4f}\n")
        f.write(f"Pixel Accuracy:  {pixel_acc:.4f}\n")
        f.write("-" * 40 + "\n")
        f.write("Per-Class IoU:\n")
        for name, iou in zip(CLASS_NAMES, per_class_iou):
            f.write(f"  {name:<15}: {iou:.4f}\n")
            
    print(f"\nFinal Test evaluation completed!")
    print(f"mIoU: {miou:.4f}")
    print(f"Results saved to: {results_path}")

    # Plotting
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(CLASS_NAMES, per_class_iou, color=[np.array(c)/255 for c in COLOR_PALETTE])
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f'{h:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.axhline(y=miou, color='red', linestyle='--', label=f'Mean (mIoU: {miou:.3f})')
    ax.set_title(f'Final Per-Class Test IoU (mIoU: {miou:.3f})', fontsize=14, pad=20)
    ax.set_ylim(0, 1.1)
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, "final_test_iou_chart.png"), dpi=300)
    
if __name__ == "__main__":
    run_evaluation()
