import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

class PillarFeatureNet(nn.Module):
    """Extract features from pillars - OUTPUTS 256 FEATURES"""

    def __init__(self, feature_dim=64):
        super().__init__()
        self.feature_dim = feature_dim

        self.conv1 = nn.Conv1d(10, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 1)  # Increased
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, feature_dim, 1)  # Final output
        self.bn3 = nn.BatchNorm1d(feature_dim)

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        B, N, P, _ = voxels.shape

        # Compute mean of points in each voxel
        points_xyz = voxels[:, :, :, :3]
        points_mean_xyz = points_xyz.sum(dim=2, keepdim=True) / P

        # Compute offset from mean
        f_offset = points_xyz - points_mean_xyz

        # Create features: [x, y, z, intensity, offset_x, offset_y, offset_z, mean_x, mean_y, mean_z]
        features_list = []
        features_list.append(voxels)  # 4 features
        features_list.append(f_offset)  # 3 features
        mean_expanded = points_mean_xyz.expand(-1, -1, P, -1)  # 3 features
        features_list.append(mean_expanded)

        # Concatenate all features
        features = torch.cat(features_list, dim=-1)  # (B, N, P, 10)

        # Reshape for conv1d
        features = features.reshape(B * N, P, 10).transpose(1, 2)

        # Apply MLP with more layers
        x = F.relu(self.bn1(self.conv1(features)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Max pooling over points
        x = torch.max(x, dim=2)[0]  # (B * N, feature_dim)

        # Reshape back
        x = x.reshape(B, N, self.feature_dim)

        return x


class PointPillarsBackbone(nn.Module):
    """Complete PointPillars backbone - OUTPUTS 256 FEATURES"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config

        # Get feature dimension from config or use default
        self.feature_dim = config.get('feature_dim', 256)

        # Pillar feature network - output 256 features
        self.pfn = PillarFeatureNet(feature_dim=self.feature_dim)

        # 2D CNN backbone that outputs 256 features
        self.backbone = nn.Sequential(
            # Initial projection to 256
            nn.Conv2d(self.feature_dim, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Middle layers
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Bottleneck
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),

            # Upsample path with skip connections (simplified)
            nn.Upsample(size=(50, 50), mode='bilinear', align_corners=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.Upsample(size=(100, 100), mode='bilinear', align_corners=True),
            nn.Conv2d(256, self.feature_dim, 3, padding=1),  # Output 256 features
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(),
        )

    def scatter_pillars_to_image(self, pillar_features: torch.Tensor,
                                coords: torch.Tensor,
                                grid_size: Tuple[int, int]) -> torch.Tensor:
        B, N, C = pillar_features.shape
        H, W = grid_size

        # Create empty image
        pseudo_image = torch.zeros(B, C, H, W, device=pillar_features.device)

        # Get coordinates for each batch
        for b in range(B):
            batch_coords = coords[b]

            if len(batch_coords) > 0 and batch_coords.shape[1] >= 2:
                x_coords = batch_coords[:, 0].long()
                y_coords = batch_coords[:, 1].long()

                # Clamp to valid range
                x_coords = torch.clamp(x_coords, 0, H-1)
                y_coords = torch.clamp(y_coords, 0, W-1)

                # Scatter features
                for i in range(min(N, len(x_coords))):
                    x = x_coords[i].item()
                    y = y_coords[i].item()
                    pseudo_image[b, :, x, y] = pillar_features[b, i]

        return pseudo_image

    def forward(self, voxels: torch.Tensor, coords: torch.Tensor,
                num_points: torch.Tensor) -> torch.Tensor:
        # Extract pillar features - outputs (B, N, 256)
        pillar_features = self.pfn(voxels)

        # Create pseudo-image
        pseudo_image = self.scatter_pillars_to_image(
            pillar_features, coords, grid_size=(100, 100)
        )

        # Process through 2D CNN
        features = self.backbone(pseudo_image)

        return features