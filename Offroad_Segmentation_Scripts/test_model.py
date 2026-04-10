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
COLOR_PALETTE = np.array([
    [34, 139, 34], [0, 255, 0], [210, 180, 140], [139, 90, 43], [128, 128, 0],
    [255, 105, 180], [139, 69, 19], [128, 128, 128], [160, 82, 45], [135, 206, 235]
], dtype=np.uint8)

def test_model():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'segmentation_head.pth')
    image_path = os.path.join(script_dir, '..', 'drive-download-20260406T085550Z-3-001', 'Before -20260406T085553Z-3-001', 'Before', 'IMG-20260404-WA0016.jpg')
    output_path = os.path.join(script_dir, 'test_output.png')

    # Load DINOv2
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14").eval().to(DEVICE)
    
    # Load Model (10-class)
    model = LegacyHead(384, 10, W_TRAIN // 14, H_TRAIN // 14)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE), strict=False)
    model.eval().to(DEVICE)

    transform = transforms.Compose([
        transforms.Resize((H_TRAIN, W_TRAIN)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Inference
    img_pil = Image.open(image_path).convert("RGB")
    input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
        logits = model(feats)
        preds = F.interpolate(logits, size=(img_pil.size[1], img_pil.size[0]), mode='bilinear', align_corners=False)
        mask = torch.argmax(preds[0], dim=0).cpu().numpy().astype(np.uint8)

    # Colorize Mask
    color_mask = np.zeros((img_pil.size[1], img_pil.size[0], 3), dtype=np.uint8)
    for i, color in enumerate(COLOR_PALETTE):
        color_mask[mask == i] = color

    # Overlay
    img_np = np.array(img_pil)
    overlay = (img_np * 0.5 + color_mask * 0.5).astype(np.uint8)

    # Create Side-by-Side Visualization
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    axes[0].imshow(img_pil)
    axes[0].set_title("Original Image", fontsize=15, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(color_mask)
    axes[1].set_title("Color Mask", fontsize=15, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay Blend", fontsize=15, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"Test inference complete! Result saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    test_model()
