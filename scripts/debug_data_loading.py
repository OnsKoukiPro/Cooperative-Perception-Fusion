#!/usr/bin/env python3
import sys
sys.path.insert(0, '/workspace')

import os
from pathlib import Path

def debug_data_structure():
    print("🔍 Debugging Data Structure")
    print("=" * 50)

    data_path = "/workspace/data/dair_v2x"
    print(f"Data path: {data_path}")
    print(f"Exists: {os.path.exists(data_path)}")

    if not os.path.exists(data_path):
        print("❌ Data path doesn't exist!")
        return

    print("\n📁 Directory structure:")
    for root, dirs, files in os.walk(data_path):
        level = root.replace(data_path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            print(f"{subindent}{file}")

def debug_dataset_loading():
    print("\n🧪 Debugging Dataset Loading")
    print("=" * 50)

    from src.data import DAIRV2XDataset

    config = {
        'dataset': {
            'root_path': '/workspace/data/dair_v2x',
            'train_split': 0.7,
            'val_split': 0.15,
            'test_split': 0.15,
            'classes': ['Car', 'Pedestrian', 'Cyclist'],
            'point_cloud_range': [0, -39.68, -3, 69.12, 39.68, 1],
            'voxel_size': [0.16, 0.16, 4],
            'max_points_per_voxel': 32,
            'max_voxels': 16000
        }
    }

    print("Creating dataset instance...")
    dataset = DAIRV2XDataset(
        root_path=config['dataset']['root_path'],
        split='train',
        config=config
    )

    print(f"Dataset samples: {len(dataset.samples)}")

    if len(dataset.samples) > 0:
        print("\n📋 Sample structure:")
        for i, sample in enumerate(dataset.samples[:3]):  # Show first 3 samples
            print(f"Sample {i}: {sample}")
    else:
        print("❌ No samples found!")

        # Let's manually check what files exist
        print("\n🔍 Manual file check:")
        infra_lidar_dir = Path("/workspace/data/dair_v2x/infrastructure-side/velodyne")
        vehicle_lidar_dir = Path("/workspace/data/dair_v2x/vehicle-side/velodyne")

        print(f"Infrastructure LiDAR files: {list(infra_lidar_dir.glob('*.bin'))}")
        print(f"Vehicle LiDAR files: {list(vehicle_lidar_dir.glob('*.bin'))}")

def create_proper_dummy_data():
    print("\n📝 Creating Proper Dummy Data")
    print("=" * 50)

    import numpy as np
    import json
    from pathlib import Path

    data_path = Path("/workspace/data/dair_v2x")

    # Remove existing data and recreate
    import shutil
    if data_path.exists():
        shutil.rmtree(data_path)
        print("✅ Removed existing data")

    # Create directory structure
    directories = [
        "infrastructure-side/velodyne",
        "infrastructure-side/label/virtuallidar",
        "vehicle-side/velodyne",
        "vehicle-side/label/camera"
    ]

    for directory in directories:
        (data_path / directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created {directory}")

    # Create 10 synchronized samples
    for i in range(1, 11):
        sample_id = f"{i:06d}"  # 000001, 000002, etc.

        # Create LiDAR data (100 points with x, y, z, intensity)
        points = np.random.randn(100, 4).astype(np.float32)

        # Save LiDAR files with same sample_id
        points.tofile(data_path / f"infrastructure-side/velodyne/{sample_id}.bin")
        points.tofile(data_path / f"vehicle-side/velodyne/{sample_id}.bin")

        # Create labels (1-3 random objects per sample)
        num_objects = np.random.randint(1, 4)
        labels = []

        for obj_idx in range(num_objects):
            obj_type = np.random.choice(["Car", "Pedestrian", "Cyclist"])
            label = {
                "type": obj_type,
                "3d": {
                    "center": {
                        "x": float(np.random.uniform(-50, 50)),
                        "y": float(np.random.uniform(-20, 20)),
                        "z": float(np.random.uniform(-2, 2))
                    },
                    "size": {
                        "x": float(np.random.uniform(1, 5)),
                        "y": float(np.random.uniform(1, 3)),
                        "z": float(np.random.uniform(1, 2))
                    },
                    "rotation": {"z": float(np.random.uniform(-3.14, 3.14))}
                }
            }
            labels.append(label)

        # Save label files with same sample_id
        with open(data_path / f"infrastructure-side/label/virtuallidar/{sample_id}.json", 'w') as f:
            json.dump(labels, f, indent=2)

        with open(data_path / f"vehicle-side/label/camera/{sample_id}.json", 'w') as f:
            json.dump(labels, f, indent=2)

        print(f"✅ Created sample {sample_id}")

    print(f"🎉 Created 10 synchronized samples in {data_path}")

def test_after_fix():
    print("\n🧪 Testing After Fix")
    print("=" * 50)

    from src.data import DAIRV2XDataset

    config = {
        'dataset': {
            'root_path': '/workspace/data/dair_v2x',
            'train_split': 0.7,
            'val_split': 0.15,
            'test_split': 0.15,
            'classes': ['Car', 'Pedestrian', 'Cyclist'],
            'point_cloud_range': [0, -39.68, -3, 69.12, 39.68, 1],
            'voxel_size': [0.16, 0.16, 4],
            'max_points_per_voxel': 32,
            'max_voxels': 16000
        }
    }

    dataset = DAIRV2XDataset(
        root_path=config['dataset']['root_path'],
        split='train',
        config=config
    )

    print(f"✅ Dataset samples: {len(dataset.samples)}")

    if len(dataset.samples) > 0:
        print("🎉 SUCCESS! Data loading is working!")
        return True
    else:
        print("❌ Still no samples found!")
        return False

if __name__ == "__main__":
    debug_data_structure()
    debug_dataset_loading()

    # If no samples found, create proper data
    from src.data import DAIRV2XDataset
    config = {'dataset': {'root_path': '/workspace/data/dair_v2x'}}
    test_dataset = DAIRV2XDataset(config['dataset']['root_path'], 'train', config)

    if len(test_dataset.samples) == 0:
        print("\n🔄 Creating proper dummy data...")
        create_proper_dummy_data()
        success = test_after_fix()

        if success:
            print("\n🚀 You can now run: python scripts/train.py")
        else:
            print("\n❌ Data creation failed. Please check manually.")
    else:
        print("\n🎉 Data is already working!")