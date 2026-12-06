# Create: /workspace/src/models/backbones/medium_pointpillars.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class MediumPillarFeatureNet(nn.Module):
    """Medium complexity pillar feature extraction"""

    def __init__(self, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim

        # Medium complexity MLP
        self.conv1 = nn.Conv1d(10, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, feature_dim, 1)
        self.bn3 = nn.BatchNorm1d(feature_dim)

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        B, N, P, _ = voxels.shape

        # Compute mean of points in each voxel
        points_xyz = voxels[:, :, :, :3]
        points_mean_xyz = points_xyz.mean(dim=2, keepdim=True)
        f_offset = points_xyz - points_mean_xyz

        # Original features plus mean features
        mean_expanded = points_mean_xyz.expand(-1, -1, P, -1)

        # Features: [x, y, z, intensity, offset_x, offset_y, offset_z, mean_x, mean_y, mean_z]
        features = torch.cat([voxels, f_offset, mean_expanded], dim=-1)  # 10 features

        # Reshape for conv1d
        features = features.reshape(B * N, P, 10).transpose(1, 2)

        # Apply MLP
        x = F.relu(self.bn1(self.conv1(features)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Max pooling
        x = torch.max(x, dim=2)[0]
        x = x.reshape(B, N, self.feature_dim)

        return x


class MediumPointPillarsBackbone(nn.Module):
    """Medium complexity PointPillars backbone"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.feature_dim = config.get('feature_dim', 128)

        self.pfn = MediumPillarFeatureNet(feature_dim=self.feature_dim)

        # Medium 2D CNN
        self.backbone = nn.Sequential(
            # Block 1
            nn.Conv2d(self.feature_dim, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            # Block 2
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # Block 3
            nn.Conv2d(128, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            # Upsample path
            nn.Upsample(size=(50, 50), mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Upsample(size=(100, 100), mode='bilinear', align_corners=True),
            nn.Conv2d(128, self.feature_dim, 3, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(),
        )

        self.grid_size = (100, 100)

    def scatter_pillars_to_image(self, pillar_features: torch.Tensor,
                                 coords: torch.Tensor,
                                 voxel_mask: torch.Tensor = None) -> torch.Tensor:
        B, N, C = pillar_features.shape
        H, W = self.grid_size

        # Create empty image
        pseudo_image = torch.zeros(B, C, H, W, device=pillar_features.device)

        # Use mask if provided
        if voxel_mask is not None:
            valid_mask = voxel_mask
        else:
            # Assume all voxels are valid
            valid_mask = torch.ones(B, N, dtype=torch.bool, device=pillar_features.device)

        for b in range(B):
            batch_coords = coords[b]
            batch_features = pillar_features[b]
            batch_mask = valid_mask[b]

            # Only process valid voxels
            valid_indices = torch.where(batch_mask)[0]

            if len(valid_indices) > 0:
                valid_coords = batch_coords[valid_indices]
                valid_features = batch_features[valid_indices]

                x_coords = valid_coords[:, 0].long()
                y_coords = valid_coords[:, 1].long()

                # Clamp coordinates
                x_coords = torch.clamp(x_coords, 0, H-1)
                y_coords = torch.clamp(y_coords, 0, W-1)

                # Scatter valid features
                for i in range(len(valid_coords)):
                    x = x_coords[i].item()
                    y = y_coords[i].item()
                    pseudo_image[b, :, x, y] = valid_features[i]

        return pseudo_image

    def forward(self, voxels: torch.Tensor, coords: torch.Tensor,
                num_points: torch.Tensor, voxel_mask: torch.Tensor = None) -> torch.Tensor:
        # Extract pillar features
        pillar_features = self.pfn(voxels)

        # Create pseudo-image using mask
        pseudo_image = self.scatter_pillars_to_image(pillar_features, coords, voxel_mask)

        # Process through 2D CNN
        features = self.backbone(pseudo_image)

        return features