# Create: /workspace/src/models/ultra_light_cooperative.py
import torch
import torch.nn as nn

class UltraLightCooperative(nn.Module):
    """Ultra-light cooperative model for 6GB GPU"""

    def __init__(self, config):
        super().__init__()

        from src.models.backbones.ultra_light_pointpillars import UltraLightPointPillarsBackbone

        # Individual backbones
        self.infra_backbone = UltraLightPointPillarsBackbone(config)
        self.vehicle_backbone = UltraLightPointPillarsBackbone(config)

        # Ultra-simple fusion: average features
        self.fusion_type = config.get('fusion', {}).get('type', 'average')

        # Ultra-light detection head
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),  # Tiny
            nn.ReLU(),
            nn.Conv2d(16, 8, 3, padding=1),   # Even tinier
            nn.ReLU(),
        )

        self.cls_head = nn.Conv2d(8, 1, 1)    # 1 class
        self.reg_head = nn.Conv2d(8, 7, 1)    # 7 box parameters

        # Memory saving: enable gradient checkpointing
        self.set_gradient_checkpointing(True)

    def set_gradient_checkpointing(self, enable=True):
        """Enable gradient checkpointing to save memory"""
        for module in [self.infra_backbone, self.vehicle_backbone, self.head]:
            module.gradient_checkpointing = enable

    def forward(self, batch):
        # Process infrastructure
        infra_features = self.infra_backbone(
            batch['infra_voxels'],
            batch['infra_coords'],
            batch['infra_num_points']
        )

        # Process vehicle
        vehicle_features = self.vehicle_backbone(
            batch['vehicle_voxels'],
            batch['vehicle_coords'],
            batch['vehicle_num_points']
        )

        # Simple fusion: average
        fused_features = (infra_features + vehicle_features) / 2

        # Head
        features = self.head(fused_features)
        cls_preds = self.cls_head(features)
        box_preds = self.reg_head(features)

        return {
            'cls_preds': cls_preds,
            'box_preds': box_preds
        }