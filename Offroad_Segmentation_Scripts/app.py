import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np
import io
import base64

app = Flask(__name__)

# ============================================================================
# Model Architectures
# ============================================================================

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    def forward(self, x):
        size = x.shape[-2:]
        for mod in self: x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates, out_channels=256):
        super().__init__()
        modules = [nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU())]
        for rate in atrous_rates: modules.append(ASPPConv(in_channels, out_channels, rate))
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
    def forward(self, x):
        res = torch.cat([conv(x) for conv in self.convs], dim=1)
        return self.project(res)

class DeepLabV3HybridHead(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.aspp = ASPP(in_channels, [6, 12, 18], out_channels=256)
        self.classifier = nn.Conv2d(256, out_channels, 1)
    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.classifier(self.aspp(x))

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
# Globals & Utilities
# ============================================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
W_TRAIN, H_TRAIN = 476, 266 
COLOR_PALETTE = np.array([
    [0, 0, 0], [34, 139, 34], [0, 255, 0], [210, 180, 140], [139, 90, 43],
    [128, 128, 0], [255, 105, 180], [139, 69, 19], [128, 128, 128], [160, 82, 45], [135, 206, 235]
], dtype=np.uint8)
CLASS_NAMES = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

model = None
backbone = None

def load_model():
    global model, backbone
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14").eval().to(DEVICE)
    path = os.path.join(os.path.dirname(__file__), 'segmentation_head.pth')
    if not os.path.exists(path): return
    sd = torch.load(path, map_location=DEVICE)
    if 'stem.0.weight' in sd:
        model = LegacyHead(384, 10, W_TRAIN // 14, H_TRAIN // 14)
    else:
        model = DeepLabV3HybridHead(384, 11, W_TRAIN // 14, H_TRAIN // 14)
    model.load_state_dict(sd, strict=False)
    model.eval().to(DEVICE)

# ============================================================================
# Routes
# ============================================================================

def compute_iou(pred_mask, gt_mask, num_classes=10):
    """Compute mean IoU between two numpy masks."""
    iou_list = []
    for cls in range(num_classes):
        pred_inds = pred_mask == cls
        target_inds = gt_mask == cls
        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()
        if union > 0:
            iou_list.append(intersection / union)
    return np.mean(iou_list) if iou_list else 0.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files: return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')
    orig_w, orig_h = img.size
    
    # Optional mask
    gt_mask_file = request.files.get('mask')
    gt_mask = None
    if gt_mask_file:
        gt_mask = np.array(Image.open(gt_mask_file.stream).convert('L'))
        # Simple resize if needed
        if gt_mask.shape != (orig_h, orig_w):
            gt_mask = np.array(Image.fromarray(gt_mask).resize((orig_w, orig_h), Image.NEAREST))
    
    transform = transforms.Compose([
        transforms.Resize((H_TRAIN, W_TRAIN)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
        logits = model(feats)
        preds = F.interpolate(logits, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
        mask = torch.argmax(preds[0], dim=0).cpu().numpy().astype(np.uint8)

    # Colorize
    color_mask = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    for i, color in enumerate(COLOR_PALETTE[:model.classifier.out_channels]):
        color_mask[mask == i] = color
    
    # Overlay Blend
    img_np = np.array(img)
    overlay_blend = (img_np * 0.4 + color_mask * 0.6).astype(np.uint8)
    
    # Stats
    counts = np.bincount(mask.flatten(), minlength=model.classifier.out_channels)
    stats = []
    for i in range(len(counts)):
        if counts[i] > 0:
            stats.append({
                "name": CLASS_NAMES[i],
                "percentage": float(counts[i]/mask.size),
                "color": COLOR_PALETTE[i].tolist()
            })
    
    # IoU Score
    iou_score = None
    if gt_mask is not None:
        iou_score = float(compute_iou(mask, gt_mask, model.classifier.out_channels))

    # Encode images
    def encode_img(img_arr):
        pil_img = Image.fromarray(img_arr)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    
    return jsonify({
        "original": encode_img(img_np),
        "mask": encode_img(color_mask),
        "overlay": encode_img(overlay_blend),
        "stats": stats,
        "iou": iou_score
    })

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
