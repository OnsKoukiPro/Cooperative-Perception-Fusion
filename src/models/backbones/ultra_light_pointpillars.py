# Create: /workspace/src/models/backbones/ultra_light_pointpillars.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

class UltraLightPillarFeatureNet(nn.Module):
    """Extremely lightweight pillar feature extraction"""

    def __init__(self, feature_dim=32):  # REDUCED from 64 to 32
        super().__init__()
        self.feature_dim = feature_dim

        # Minimal MLP - using only 2 conv layers
        self.conv1 = nn.Conv1d(7, 32, 1)  # REDUCED from 64 to 32
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, feature_dim, 1)
        self.bn2 = nn.BatchNorm1d(feature_dim)

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        B, N, P, _ = voxels.shape

        # Simplified feature computation
        points_xyz = voxels[:, :, :, :3]
        points_mean_xyz = points_xyz.mean(dim=2, keepdim=True)
        f_offset = points_xyz - points_mean_xyz

        # Minimal features: [x, y, z, intensity, offset_x, offset_y, offset_z]
        features = torch.cat([voxels, f_offset], dim=-1)  # 7 features instead of 10

        # Reshape for conv1d
        features = features.reshape(B * N, P, 7).transpose(1, 2)  # 7 features

        # Apply minimal MLP
        x = F.relu(self.bn1(self.conv1(features)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Max pooling
        x = torch.max(x, dim=2)[0]
        x = x.reshape(B, N, self.feature_dim)

        return x


class UltraLightPointPillarsBackbone(nn.Module):
    """Ultra-lightweight PointPillars backbone"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config

        # Use only 32 features total
        self.feature_dim = 32

        # Pillar feature network
        self.pfn = UltraLightPillarFeatureNet(feature_dim=self.feature_dim)

        # Ultra-light 2D CNN
        self.backbone = nn.Sequential(
            # Block 1 - tiny
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            # Block 2 - tiny
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            # Block 3 - tiny
            nn.Conv2d(64, 32, 3, stride=1, padding=1),
            nn.ReLU(),

            # Simple upsampling
            nn.Upsample(size=(50, 50), mode='bilinear', align_corners=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )

        # Use smaller grid to save memory
        self.grid_size = (50, 50)  # HALVED from 100x100

    def scatter_pillars_to_image(self, pillar_features: torch.Tensor,
                                 coords: torch.Tensor) -> torch.Tensor:
        B, N, C = pillar_features.shape
        H, W = self.grid_size

        # Create empty image
        pseudo_image = torch.zeros(B, C, H, W, device=pillar_features.device)

        # Scale coordinates to fit smaller grid
        for b in range(B):
            batch_coords = coords[b]

            if len(batch_coords) > 0 and batch_coords.shape[1] >= 2:
                # Scale coordinates from original 100x100 to 50x50
                x_coords = (batch_coords[:, 0].float() * 0.5).long()  # Scale by 0.5
                y_coords = (batch_coords[:, 1].float() * 0.5).long()  # Scale by 0.5

                # Clamp
                x_coords = torch.clamp(x_coords, 0, H-1)
                y_coords = torch.clamp(y_coords, 0, W-1)

                # Simple scattering - process in chunks to save memory
                chunk_size = 50
                for i in range(0, min(N, len(x_coords)), chunk_size):
                    end_idx = min(i + chunk_size, N, len(x_coords))
                    for j in range(i, end_idx):
                        x = x_coords[j].item()
                        y = y_coords[j].item()
                        if j < pillar_features.shape[1]:
                            pseudo_image[b, :, x, y] = pillar_features[b, j]

        return pseudo_image

    def forward(self, voxels: torch.Tensor, coords: torch.Tensor,
                num_points: torch.Tensor) -> torch.Tensor:
        # Extract pillar features
        pillar_features = self.pfn(voxels)

        # Create pseudo-image with smaller grid
        pseudo_image = self.scatter_pillars_to_image(pillar_features, coords)

        # Process through ultra-light backbone
        features = self.backbone(pseudo_image)

        return features