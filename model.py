import torch
import torch.nn as nn
import torchvision.models as models


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: channel attention cho feature fusion."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1) if False else nn.Identity(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(x)
        return x * w


class CropActionPredictor(nn.Module):
    """
    Improved Dual-Stream Model cho Pick-and-Place:
    - Stream 1 (Detail): MobileNetV3-Large trên YOLO crop (3, 224, 224) → 960-dim
    - Stream 2 (Context): MobileNetV3-Small trên full frame (3, 128, 128) → 576-dim
    - Bbox encoder: 4 → 64 (vị trí vật thể trong frame)
    - SE attention fusion → Regression head → 5 joint values

    Cải tiến so với v1:
    - Thêm context từ full frame (giải quyết mất thông tin không gian)
    - Freeze ít hơn (4 blocks thay vì 8) → học nhiều hơn
    - SE attention fusion → kết hợp thông minh hơn
    - Wider head + deeper bbox encoder
    """

    def __init__(self, num_outputs=5, dropout_rate=0.3):
        super().__init__()

        # === Stream 1: Detail (crop) - MobileNetV3-Large ===
        crop_backbone = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        self.crop_features = crop_backbone.features
        self.crop_pool = crop_backbone.avgpool
        crop_dim = 960

        # Freeze chỉ 4 blocks đầu (thay vì 8) → cho model học nhiều hơn
        for i, layer in enumerate(self.crop_features):
            if i < 4:
                for p in layer.parameters():
                    p.requires_grad = False

        # === Stream 2: Context (full frame) - MobileNetV3-Small ===
        ctx_backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.ctx_features = ctx_backbone.features
        self.ctx_pool = ctx_backbone.avgpool
        ctx_dim = 576

        # Freeze 4 blocks đầu của context stream
        for i, layer in enumerate(self.ctx_features):
            if i < 4:
                for p in layer.parameters():
                    p.requires_grad = False

        # === Bbox position encoder (richer spatial info) ===
        self.bbox_encoder = nn.Sequential(
            nn.Linear(4, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # === Feature fusion with SE attention ===
        fused_dim = crop_dim + ctx_dim + 64  # 960 + 576 + 64 = 1600
        self.se_attention = SEBlock(fused_dim, reduction=8)

        # === Regression head (wider) ===
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_outputs)
        )

    def forward(self, crop_image, context_image, bbox):
        """
        Args:
            crop_image: (batch, 3, 224, 224) - YOLO cropped ROI
            context_image: (batch, 3, 128, 128) - Full frame resized
            bbox: (batch, 4) - normalized [cx, cy, w, h]
        Returns:
            (batch, num_outputs) - predicted joint values
        """
        # Detail stream
        c = self.crop_features(crop_image)
        c = self.crop_pool(c)
        c = torch.flatten(c, 1)  # (batch, 960)

        # Context stream
        x = self.ctx_features(context_image)
        x = self.ctx_pool(x)
        x = torch.flatten(x, 1)  # (batch, 576)

        # Bbox encoding
        b = self.bbox_encoder(bbox)  # (batch, 64)

        # Fusion + SE attention
        fused = torch.cat([c, x, b], dim=1)  # (batch, 1600)
        fused = self.se_attention(fused)

        return self.head(fused)


if __name__ == "__main__":
    print("[*] Test CropActionPredictor (Dual-Stream v2)...")
    model = CropActionPredictor(num_outputs=5)

    dummy_crop = torch.randn(4, 3, 224, 224)
    dummy_ctx = torch.randn(4, 3, 128, 128)
    dummy_bbox = torch.rand(4, 4)
    output = model(dummy_crop, dummy_ctx, dummy_bbox)

    print(f"Crop input:    {dummy_crop.shape}")
    print(f"Context input: {dummy_ctx.shape}")
    print(f"Bbox input:    {dummy_bbox.shape}")
    print(f"Output:        {output.shape}")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total:,} total | {trainable:,} trainable | {total-trainable:,} frozen")
    print("[*] OK!")
