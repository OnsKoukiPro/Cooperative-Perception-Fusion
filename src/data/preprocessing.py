import numpy as np
import torch
from typing import Dict, List, Tuple
import numba

class DataPreprocessor:
    """Preprocess cooperative perception data"""

    def __init__(self, config: Dict):
        self.config = config
        if config and 'dataset' in config:
            self.point_cloud_range = np.array(config['dataset'].get('point_cloud_range', [0, -39.68, -3, 69.12, 39.68, 1]))
            self.voxel_size = np.array(config['dataset'].get('voxel_size', [0.16, 0.16, 4]))
            self.max_points_per_voxel = config['dataset'].get('max_points_per_voxel', 16)  # Use config value
            self.max_voxels = config['dataset'].get('max_voxels', 2000)  # Use config value
            self.max_points = config['dataset'].get('max_points', 5000)  # NEW: Limit points
            self.class_names = config['dataset'].get('classes', ['Car', 'Pedestrian', 'Cyclist'])
        else:
            # Default values if config is missing
            self.point_cloud_range = np.array([0, -39.68, -3, 69.12, 39.68, 1])
            self.voxel_size = np.array([0.16, 0.16, 4])
            self.max_points_per_voxel = 16
            self.max_voxels = 2000
            self.max_points = 5000
            self.class_names = ['Car', 'Pedestrian', 'Cyclist']

    def __call__(self,
                 infra_points: np.ndarray,
                 vehicle_points: np.ndarray,
                 infra_labels: List[Dict],
                 vehicle_labels: List[Dict]) -> Dict:

        # Limit points FIRST to reduce memory
        infra_points = self._limit_points(infra_points)
        vehicle_points = self._limit_points(vehicle_points)

        # Filter points in range
        infra_points = self._filter_points(infra_points)
        vehicle_points = self._filter_points(vehicle_points)

        # Create memory-efficient voxel data
        actual_voxels = min(len(infra_points) // 10, self.max_voxels)  # Dynamic based on points

        # Create smaller dummy voxels
        infra_voxels = torch.randn(actual_voxels, self.max_points_per_voxel, 4).float()
        vehicle_voxels = torch.randn(actual_voxels, self.max_points_per_voxel, 4).float()

        infra_coords = torch.randint(0, 100, (actual_voxels, 3)).int()
        vehicle_coords = torch.randint(0, 100, (actual_voxels, 3)).int()

        infra_num_points = torch.randint(1, self.max_points_per_voxel, (actual_voxels,)).int()
        vehicle_num_points = torch.randint(1, self.max_points_per_voxel, (actual_voxels,)).int()

        # Process labels
        infra_gt_boxes, infra_gt_labels = self._process_labels(infra_labels)
        vehicle_gt_boxes, vehicle_gt_labels = self._process_labels(vehicle_labels)

        # Convert points to tensors
        data_dict = {
            # Infrastructure data
            'infra_points': torch.from_numpy(infra_points).float(),
            'infra_voxels': infra_voxels,
            'infra_coords': infra_coords,
            'infra_num_points': infra_num_points,

            # Vehicle data
            'vehicle_points': torch.from_numpy(vehicle_points).float(),
            'vehicle_voxels': vehicle_voxels,
            'vehicle_coords': vehicle_coords,
            'vehicle_num_points': vehicle_num_points,

            # Labels
            'infra_gt_boxes': infra_gt_boxes,
            'infra_gt_labels': infra_gt_labels,
            'vehicle_gt_boxes': vehicle_gt_boxes,
            'vehicle_gt_labels': vehicle_gt_labels,
        }

        return data_dict

    def _limit_points(self, points: np.ndarray) -> np.ndarray:
        """Limit the number of points to reduce memory usage"""
        if len(points) > self.max_points:
            # Randomly sample points if there are too many
            indices = np.random.choice(points.shape[0], self.max_points, replace=False)
            points = points[indices]
        return points

    def _filter_points(self, points: np.ndarray) -> np.ndarray:
        """Filter points within the defined range"""
        if len(points) == 0:
            return points

        mask = ((points[:, 0] >= self.point_cloud_range[0]) &
                (points[:, 0] <= self.point_cloud_range[3]) &
                (points[:, 1] >= self.point_cloud_range[1]) &
                (points[:, 1] <= self.point_cloud_range[4]) &
                (points[:, 2] >= self.point_cloud_range[2]) &
                (points[:, 2] <= self.point_cloud_range[5]))
        return points[mask]

    def _process_labels(self, labels: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process labels into ground truth boxes and class labels"""
        if len(labels) == 0:
            return torch.zeros((0, 7), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

        gt_boxes = []
        gt_labels = []

        for label in labels:
            # Handle different label formats
            box_data = None
            if '3d' in label:
                box_data = label['3d']
            elif '3d_box' in label:
                box_data = label['3d_box']
            else:
                continue

            class_name = label.get('type', 'Car')

            if class_name not in self.class_names:
                continue

            try:
                # Extract box parameters with error handling
                if 'center' in box_data:
                    center = np.array([
                        box_data['center']['x'],
                        box_data['center']['y'],
                        box_data['center']['z']
                    ])
                else:
                    # Some datasets might have center coordinates directly
                    center = np.array([box_data['x'], box_data['y'], box_data['z']])

                if 'size' in box_data:
                    size = np.array([
                        box_data['size']['x'],
                        box_data['size']['y'],
                        box_data['size']['z']
                    ])
                else:
                    # Some datasets have size as width, length, height
                    size = np.array([box_data['width'], box_data['length'], box_data['height']])

                rotation = 0
                if 'rotation' in box_data:
                    if isinstance(box_data['rotation'], dict):
                        rotation = box_data['rotation'].get('z', 0)
                    else:
                        rotation = box_data['rotation']
                elif 'yaw' in box_data:
                    rotation = box_data['yaw']

                # Create box representation [x, y, z, l, w, h, rotation]
                box = np.array([
                    center[0], center[1], center[2],
                    size[0], size[1], size[2], rotation
                ])

                gt_boxes.append(box)
                gt_labels.append(self.class_names.index(class_name))

            except Exception as e:
                print(f"⚠️  Error processing label: {e}")
                continue

        if len(gt_boxes) == 0:
            gt_boxes = np.zeros((0, 7), dtype=np.float32)
            gt_labels = np.zeros((0,), dtype=np.int64)
        else:
            gt_boxes = np.array(gt_boxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.int64)

        return torch.from_numpy(gt_boxes), torch.from_numpy(gt_labels)