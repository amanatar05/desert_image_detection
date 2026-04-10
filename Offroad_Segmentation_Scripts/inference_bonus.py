import torch
import numpy as np
import torchvision.transforms as transforms
from PIL import Image
import cv2
import os
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Model Architecture (Matched to segmentation_head.pth state_dict)
# ============================================================================

class LegacyHead(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, 7, padding=3),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, 7, padding=3, groups=128),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)

# ============================================================================
# Palette (10 Classes)
# ============================================================================

# Assuming the 10 classes are 1-10 from the previous value_map
color_palette = np.array([
    [34, 139, 34],    # 1: Trees
    [0, 255, 0],      # 2: Lush Bushes
    [210, 180, 140],  # 3: Dry Grass
    [139, 90, 43],    # 4: Dry Bushes
    [128, 128, 0],    # 5: Ground Clutter
    [255, 105, 180],  # 6: Flowers
    [139, 69, 19],    # 7: Logs
    [128, 128, 128],  # 8: Rocks
    [160, 82, 45],    # 9: Landscape
    [135, 206, 235],  # 10: Sky
], dtype=np.uint8)

def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(len(color_palette)):
        color_mask[mask == class_id] = color_palette[class_id]
    return color_mask

# ============================================================================
# Inference
# ============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'segmentation_head.pth')
    # Base directory for the drive download
    base_drive_dir = os.path.join(script_dir, '..', 'drive-download-20260406T085550Z-3-001')
    # Actual folder containing the "Before" images
    images_dir = os.path.join(base_drive_dir, 'Before -20260406T085553Z-3-001', 'Before')
    # Submission folder
    output_dir = os.path.join(base_drive_dir, 'Antigravity')
    os.makedirs(output_dir, exist_ok=True)

    # DINOv2
    backbone_model = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14")
    backbone_model.eval().to(device)

    # Sizes from train_segmentation.py
    w_train = int(((960 / 2) // 14) * 14) # 476
    h_train = int(((540 / 2) // 14) * 14) # 266

    # Head
    classifier = LegacyHead(in_channels=384, out_channels=10, tokenW=w_train // 14, tokenH=h_train // 14)
    # Load state dict
    state_dict = torch.load(model_path, map_location=device)
    classifier.load_state_dict(state_dict, strict=False)
    classifier.eval().to(device)

    transform = transforms.Compose([
        transforms.Resize((h_train, w_train)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    bonus_images = [
        "IMG-20260404-WA0016.jpg",
        "IMG-20260404-WA0017.jpg",
        "IMG-20260404-WA0019.jpg",
        "IMG-20260404-WA0020.jpg",
        "IMG-20260404-WA0022.jpg"
    ]

    for i, img_name in enumerate(bonus_images, 1):
        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path):
            print(f"Skipping {img_name}, not found.")
            continue
        
        # Save Before
        image_pil = Image.open(img_path).convert("RGB")
        image_pil.save(os.path.join(output_dir, f"Image {i} Before.jpg"))

        # Predict
        input_tensor = transform(image_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            features = backbone_model.forward_features(input_tensor)["x_norm_patchtokens"]
            logits = classifier(features)
            # Upscale to original size
            outputs = F.interpolate(logits, size=(image_pil.size[1], image_pil.size[0]), mode="bilinear", align_corners=False)
            pred_mask = torch.argmax(outputs[0], dim=0).cpu().numpy().astype(np.uint8)
        
        # Save After
        pred_color = mask_to_color(pred_mask)
        pred_color_pil = Image.fromarray(pred_color)
        pred_color_pil.save(os.path.join(output_dir, f"Image {i} After.png"))
        
        print(f"Processed Image {i}")

if __name__ == "__main__":
    main()
