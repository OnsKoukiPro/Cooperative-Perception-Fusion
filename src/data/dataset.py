import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import open3d as o3d

from .preprocessing import DataPreprocessor

# Handle missing transforms gracefully
try:
    from .transforms import Compose, RandomRotation, RandomFlip, RandomScaling
    TRANSFORMS_AVAILABLE = True
except ImportError:
    print("⚠️  Transforms module not available, continuing without data augmentation")
    TRANSFORMS_AVAILABLE = False

    # Define dummy classes
    class Compose:
        def __init__(self, transforms):
            self.transforms = transforms
        def __call__(self, x):
            return x

    class RandomRotation:
        def __call__(self, x):
            return x

    class RandomFlip:
        def __call__(self, x):
            return x

    class RandomScaling:
        def __call__(self, x):
            return x

class DAIRV2XDataset(Dataset):
    """DAIR-V2X Cooperative Perception Dataset"""

    def __init__(self,
                 root_path: str,
                 split: str = 'train',
                 config: Dict = None,
                 transform: Optional[Compose] = None):

        self.root_path = Path(root_path)
        self.split = split
        self.config = config or {}
        self.transform = transform

        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(config)

        # Load data samples
        self.samples = self._load_samples()

        print(f"Loaded {len(self.samples)} {split} samples")

    def _load_samples(self) -> List[Dict]:
        """Load and validate data samples"""
        samples = []

        # Infrastructure data
        infra_lidar_dir = self.root_path / "infrastructure-side" / "velodyne"
        infra_label_dir = self.root_path / "infrastructure-side" / "label" / "virtuallidar"

        # Vehicle data
        vehicle_lidar_dir = self.root_path / "vehicle-side" / "velodyne"
        vehicle_label_dir = self.root_path / "vehicle-side" / "label" / "camera"

        # Check if directories exist
        if not infra_lidar_dir.exists():
            print(f"⚠️  Infrastructure LiDAR directory not found: {infra_lidar_dir}")
            return samples

        # Get synchronized pairs
        infra_files = sorted(infra_lidar_dir.glob("*.bin"))

        for infra_lidar_path in infra_files:
            sample_id = infra_lidar_path.stem

            # Find corresponding vehicle data
            vehicle_lidar_path = vehicle_lidar_dir / f"{sample_id}.bin"
            infra_label_path = infra_label_dir / f"{sample_id}.json"
            vehicle_label_path = vehicle_label_dir / f"{sample_id}.json"

            # Check if all files exist
            if (vehicle_lidar_path.exists() and
                infra_label_path.exists() and
                vehicle_label_path.exists()):

                samples.append({
                    'sample_id': sample_id,
                    'infra_lidar_path': str(infra_lidar_path),
                    'vehicle_lidar_path': str(vehicle_lidar_path),
                    'infra_label_path': str(infra_label_path),
                    'vehicle_label_path': str(vehicle_label_path)
                })

        # Split data
        split_idx = self._get_split_indices(len(samples))
        samples = [samples[i] for i in split_idx]

        return samples

    def _get_split_indices(self, total_samples: int) -> List[int]:
        """Get indices for train/val/test split"""
        if total_samples == 0:
            return []

        train_ratio = self.config.get('dataset', {}).get('train_split', 0.7)
        val_ratio = self.config.get('dataset', {}).get('val_split', 0.15)

        train_end = int(total_samples * train_ratio)
        val_end = train_end + int(total_samples * val_ratio)

        if self.split == 'train':
            return list(range(0, train_end))
        elif self.split == 'val':
            return list(range(train_end, val_end))
        else:  # test
            return list(range(val_end, total_samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        if len(self.samples) == 0:
            # Return empty data if no samples
            return self._get_empty_sample()

        sample_info = self.samples[idx]

        try:
            # Load point clouds
            infra_points = self._load_lidar(sample_info['infra_lidar_path'])
            vehicle_points = self._load_lidar(sample_info['vehicle_lidar_path'])

            # Load labels
            infra_labels = self._load_labels(sample_info['infra_label_path'])
            vehicle_labels = self._load_labels(sample_info['vehicle_label_path'])

            # Preprocess data
            data_dict = self.preprocessor(
                infra_points=infra_points,
                vehicle_points=vehicle_points,
                infra_labels=infra_labels,
                vehicle_labels=vehicle_labels
            )

            # Apply transforms for training
            if self.transform and self.split == 'train':
                data_dict = self.transform(data_dict)

            data_dict['sample_id'] = sample_info['sample_id']
            return data_dict

        except Exception as e:
            print(f"❌ Error loading sample {sample_info['sample_id']}: {e}")
            # Return empty sample on error
            return self._get_empty_sample()

    def _get_empty_sample(self) -> Dict:
        """Return an empty sample when no data is available"""
        return {
            'infra_points': torch.zeros((0, 4), dtype=torch.float32),
            'vehicle_points': torch.zeros((0, 4), dtype=torch.float32),
            'infra_voxels': torch.zeros((0, self.max_points_per_voxel, 4), dtype=torch.float32),
            'vehicle_voxels': torch.zeros((0, self.max_points_per_voxel, 4), dtype=torch.float32),
            'infra_coords': torch.zeros((0, 3), dtype=torch.int32),
            'vehicle_coords': torch.zeros((0, 3), dtype=torch.int32),
            'infra_num_points': torch.zeros((0,), dtype=torch.int32),
            'vehicle_num_points': torch.zeros((0,), dtype=torch.int32),
            'infra_gt_boxes': torch.zeros((0, 7), dtype=torch.float32),
            'vehicle_gt_boxes': torch.zeros((0, 7), dtype=torch.float32),
            'infra_gt_labels': torch.zeros((0,), dtype=torch.int64),
            'vehicle_gt_labels': torch.zeros((0,), dtype=torch.int64),
            'sample_id': 'empty'
        }

    def _load_lidar(self, path: str) -> np.ndarray:
        """Load LiDAR point cloud from .bin file"""
        try:
            points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
            return points
        except Exception as e:
            print(f"❌ Error loading LiDAR {path}: {e}")
            return np.zeros((0, 4), dtype=np.float32)

    def _load_labels(self, path: str) -> List[Dict]:
        """Load labels from JSON file"""
        try:
            with open(path, 'r') as f:
                labels = json.load(f)

            # Handle different label formats
            if isinstance(labels, list):
                return labels
            elif isinstance(labels, dict) and 'objects' in labels:
                return labels['objects']
            else:
                return []
        except Exception as e:
            print(f"❌ Error loading labels {path}: {e}")
            return []