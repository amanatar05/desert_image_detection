import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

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
# Config & Palette
# ============================================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
W_TRAIN, H_TRAIN = 476, 266
CLASS_NAMES = [
    'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes', 'Ground Clutter',
    'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]
# Use 10-class model color palette from inference_bonus.py
COLOR_PALETTE = [
    [34, 139, 34], [0, 255, 0], [210, 180, 140], [139, 90, 43], [128, 128, 0],
    [255, 105, 180], [139, 69, 19], [128, 128, 128], [160, 82, 45], [135, 206, 235]
]

def generate_accurate_graphs():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'segmentation_head.pth')
    images_dir = os.path.join(script_dir, '..', 'drive-download-20260406T085550Z-3-001', 'Before -20260406T085553Z-3-001', 'Before')
    output_dir = os.path.join(script_dir, 'bonus_round_stats')
    os.makedirs(output_dir, exist_ok=True)

    # Load DINOv2
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14").eval().to(DEVICE)
    
    # Load Model with accurate class count
    model = LegacyHead(384, 10, W_TRAIN // 14, H_TRAIN // 14)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE), strict=False)
    model.eval().to(DEVICE)

    transform = transforms.Compose([
        transforms.Resize((H_TRAIN, W_TRAIN)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    bonus_images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    
    for img_name in bonus_images:
        img_path = os.path.join(images_dir, img_name)
        img_pil = Image.open(img_path).convert("RGB")
        
        # Inference
        input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
            logits = model(feats)
            preds = F.interpolate(logits, size=(img_pil.size[1], img_pil.size[0]), mode='bilinear', align_corners=False)
            mask = torch.argmax(preds[0], dim=0).cpu().numpy().astype(np.uint8)

        # Calculate Percentages
        counts = np.bincount(mask.flatten(), minlength=10)
        percentages = 100 * counts / mask.size
        
        # Plotting
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Clean classes (only those with > 0.05% coverage)
        valid_indices = [i for i, p in enumerate(percentages) if p > 0.05]
        labels = [CLASS_NAMES[i] for i in valid_indices]
        values = [percentages[i] for i in valid_indices]
        colors = [np.array(COLOR_PALETTE[i])/255 for i in valid_indices]
        
        # Sort by value
        sorted_indices = np.argsort(values)[::-1]
        labels = [labels[i] for i in sorted_indices]
        values = [values[i] for i in sorted_indices]
        colors = [colors[i] for i in sorted_indices]

        bars = ax.bar(labels, values, color=colors, edgecolor='white', alpha=0.8)
        
        # Accurate numeric labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold', color='white')

        ax.set_title(f'Terrain Segmentation Coverage: {img_name}', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Coverage (%)', fontsize=12)
        ax.set_ylim(0, max(values) + 15) # Room for labels
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.1)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'{os.path.splitext(img_name)[0]}_coverage.png')
        plt.savefig(plot_path, dpi=300)
        plt.close()
        
        print(f"Processed {img_name} -> {os.path.abspath(plot_path)}")

if __name__ == "__main__":
    generate_accurate_graphs()
