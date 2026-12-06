# Create: /workspace/src/models/medium_cooperative.py
import torch
import torch.nn as nn

class MediumCooperative(nn.Module):
    """Medium complexity cooperative model with different fusion strategies"""

    def __init__(self, config):
        super().__init__()

        from src.models.backbones.medium_pointpillars import MediumPointPillarsBackbone

        self.infra_backbone = MediumPointPillarsBackbone(config)
        self.vehicle_backbone = MediumPointPillarsBackbone(config)

        fusion_type = config.get('fusion', {}).get('type', 'intermediate')
        self.feature_dim = config.get('feature_dim', 128)

        if fusion_type == 'intermediate':
            self.fusion = IntermediateFusion(self.feature_dim)
        elif fusion_type == 'early':
            self.fusion = EarlyFusion(self.feature_dim)
            self.combined_backbone = MediumPointPillarsBackbone(config)
        elif fusion_type == 'late':
            self.fusion = LateFusion(self.feature_dim)
        elif fusion_type == 'attention':
            self.fusion = AttentionFusion(self.feature_dim)
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

        self.fusion_type = fusion_type

        self.num_classes = config.get('head', {}).get('num_classes', 1)
        self.box_dim = config.get('head', {}).get('box_dim', 7)

        self.head = nn.Sequential(
            nn.Conv2d(self.feature_dim, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.cls_head = nn.Conv2d(32, self.num_classes, 1)
        self.reg_head = nn.Conv2d(32, self.box_dim, 1)

    def forward(self, batch):
        if self.fusion_type == 'early':
            # Get masks
            infra_mask = batch.get('infra_voxel_mask', None)
            vehicle_mask = batch.get('vehicle_voxel_mask', None)

            # Combine masks
            if infra_mask is not None and vehicle_mask is not None:
                combined_mask = torch.cat([infra_mask, vehicle_mask], dim=1)
            else:
                combined_mask = None

            combined_voxels = torch.cat([
                batch['infra_voxels'],
                batch['vehicle_voxels']
            ], dim=1)

            combined_coords = torch.cat([
                batch['infra_coords'],
                batch['vehicle_coords']
            ], dim=1)

            combined_num_points = torch.cat([
                batch['infra_num_points'],
                batch['vehicle_num_points']
            ], dim=1)

            features = self.combined_backbone(
                combined_voxels, combined_coords, combined_num_points, combined_mask
            )

        elif self.fusion_type == 'intermediate':
            # Process with masks
            infra_features = self.infra_backbone(
                batch['infra_voxels'],
                batch['infra_coords'],
                batch['infra_num_points'],
                batch.get('infra_voxel_mask', None)
            )

            vehicle_features = self.vehicle_backbone(
                batch['vehicle_voxels'],
                batch['vehicle_coords'],
                batch['vehicle_num_points'],
                batch.get('vehicle_voxel_mask', None)
            )

            features = self.fusion(infra_features, vehicle_features)

        elif self.fusion_type == 'late':
            infra_features = self.infra_backbone(
                batch['infra_voxels'],
                batch['infra_coords'],
                batch['infra_num_points'],
                batch.get('infra_voxel_mask', None)
            )

            vehicle_features = self.vehicle_backbone(
                batch['vehicle_voxels'],
                batch['vehicle_coords'],
                batch['vehicle_num_points'],
                batch.get('vehicle_voxel_mask', None)
            )

            infra_preds = self._make_predictions(infra_features)
            vehicle_preds = self._make_predictions(vehicle_features)

            return self.fusion(infra_preds, vehicle_preds)

        elif self.fusion_type == 'attention':
            infra_features = self.infra_backbone(
                batch['infra_voxels'],
                batch['infra_coords'],
                batch['infra_num_points'],
                batch.get('infra_voxel_mask', None)
            )

            vehicle_features = self.vehicle_backbone(
                batch['vehicle_voxels'],
                batch['vehicle_coords'],
                batch['vehicle_num_points'],
                batch.get('vehicle_voxel_mask', None)
            )

            features = self.fusion(infra_features, vehicle_features)

        # Make predictions
        features = self.head(features)
        cls_preds = self.cls_head(features)
        box_preds = self.reg_head(features)

        return {
            'cls_preds': cls_preds,
            'box_preds': box_preds
        }


# Different fusion strategies
class IntermediateFusion(nn.Module):
    """Intermediate fusion: concatenate features then convolve"""

    def __init__(self, feature_dim=128):
        super().__init__()

        self.fusion_layer = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(),
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(),
        )

    def forward(self, infra_features, vehicle_features):
        combined = torch.cat([infra_features, vehicle_features], dim=1)
        return self.fusion_layer(combined)


class EarlyFusion(nn.Module):
    """Early fusion marker - actual fusion happens in model forward"""

    def __init__(self, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim


class LateFusion(nn.Module):
    """Late fusion: average predictions"""

    def __init__(self, feature_dim=128):
        super().__init__()

    def forward(self, infra_preds, vehicle_preds):
        fused_preds = {}

        for key in infra_preds:
            if key in vehicle_preds:
                fused_preds[key] = (infra_preds[key] + vehicle_preds[key]) / 2
            else:
                fused_preds[key] = infra_preds[key]

        return fused_preds


class AttentionFusion(nn.Module):
    """Attention-based fusion"""

    def __init__(self, feature_dim=128):
        super().__init__()

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 1),
            nn.ReLU(),
            nn.Conv2d(feature_dim, 2, 1),
            nn.Softmax(dim=1)
        )

        self.conv = nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1)

    def forward(self, infra_features, vehicle_features):
        combined = torch.cat([infra_features, vehicle_features], dim=1)

        # Compute attention weights
        attention_weights = self.attention(combined)

        # Split attention weights
        infra_weight = attention_weights[:, 0:1, :, :]
        vehicle_weight = attention_weights[:, 1:2, :, :]

        # Weighted combination
        weighted_infra = infra_features * infra_weight
        weighted_vehicle = vehicle_features * vehicle_weight

        # Combine and convolve
        combined_weighted = weighted_infra + weighted_vehicle
        output = self.conv(combined_weighted)

        return output