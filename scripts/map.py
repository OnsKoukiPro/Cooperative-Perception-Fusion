#!/usr/bin/env python3
import sys
sys.path.insert(0, '/workspace')

import os
import json
from pathlib import Path
import shutil

def create_sample_mapping():
    """Create a mapping between infrastructure and vehicle samples"""
    print("🗺️ Creating Sample Mapping")
    print("=" * 50)

    data_path = Path("/workspace/data/dair_v2x")

    # Read the data_info.json to get the mapping
    data_info_path = data_path / "cooperative" / "data_info.json"
    if data_info_path.exists():
        with open(data_info_path, 'r') as f:
            data_info = json.load(f)
        print("✅ Loaded data_info.json")

        # Handle both list and dictionary formats
        if isinstance(data_info, list):
            print(f"📊 Data info is a list with {len(data_info)} items")
            sample_mapping = []

            for item in data_info:
                # Try different key patterns for infrastructure and vehicle IDs
                infra_id = None
                vehicle_id = None

                # Try different possible key names
                if 'infrastructure_frame' in item:
                    infra_id = item['infrastructure_frame']
                elif 'infrastructure_image_path' in item:
                    infra_id = Path(item['infrastructure_image_path']).stem

                if 'vehicle_frame' in item:
                    vehicle_id = item['vehicle_frame']
                elif 'vehicle_image_path' in item:
                    vehicle_id = Path(item['vehicle_image_path']).stem

                if infra_id and vehicle_id:
                    sample_mapping.append({
                        'infra_id': infra_id,
                        'vehicle_id': vehicle_id
                    })
                    print(f"   ✅ Mapped: {infra_id} -> {vehicle_id}")
                else:
                    print(f"   ❌ Could not map: {item}")

            print(f"🗺️ Created mapping for {len(sample_mapping)} samples")
            return sample_mapping

        elif isinstance(data_info, dict):
            # Original logic for dictionary format
            infra_frames = data_info.get('infrastructure', [])
            vehicle_frames = data_info.get('vehicle', [])

            print(f"📊 Infrastructure frames: {len(infra_frames)}")
            print(f"📊 Vehicle frames: {len(vehicle_frames)}")

            sample_mapping = []
            for infra_frame in infra_frames:
                infra_id = infra_frame.get('image_path', '').split('/')[-1].replace('.jpg', '')
                vehicle_id = infra_frame.get('vehicle_frame', '')

                if infra_id and vehicle_id:
                    sample_mapping.append({
                        'infra_id': infra_id,
                        'vehicle_id': vehicle_id
                    })

            print(f"🗺️ Created mapping for {len(sample_mapping)} samples")
            return sample_mapping
        else:
            print("❌ Unknown data_info.json format")
            return []
    else:
        print("❌ data_info.json not found")
        return []

def create_synchronized_dataset():
    """Create synchronized dataset with matching filenames"""
    print("\n🔄 Creating Synchronized Dataset")
    print("=" * 50)

    data_path = Path("/workspace/data/dair_v2x")
    sample_mapping = create_sample_mapping()

    if not sample_mapping:
        print("❌ No mapping available, creating manual mapping...")
        # Create manual mapping based on available files
        infra_files = sorted((data_path / "infrastructure-side" / "velodyne").glob("*.bin"))
        vehicle_files = sorted((data_path / "vehicle-side" / "velodyne").glob("*.bin"))

        print(f"📁 Found {len(infra_files)} infrastructure LiDAR files")
        print(f"📁 Found {len(vehicle_files)} vehicle LiDAR files")

        # Create sequential mapping
        sample_mapping = []
        min_len = min(len(infra_files), len(vehicle_files))
        for i in range(min_len):
            infra_id = infra_files[i].stem
            vehicle_id = vehicle_files[i].stem
            sample_mapping.append({
                'infra_id': infra_id,
                'vehicle_id': vehicle_id
            })
        print(f"🗺️ Created manual mapping for {len(sample_mapping)} samples")

    # Create synchronized directory structure
    sync_path = data_path / "synchronized"
    if sync_path.exists():
        shutil.rmtree(sync_path)

    directories = [
        "infrastructure-side/velodyne",
        "infrastructure-side/label/virtuallidar",
        "vehicle-side/velodyne",
        "vehicle-side/label/camera"
    ]

    for directory in directories:
        (sync_path / directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created {directory}")

    # Create synchronized samples with matching names
    successful_samples = 0
    for i, mapping in enumerate(sample_mapping):
        sync_id = f"{i+1:06d}"  # 000001, 000002, etc.
        infra_id = mapping['infra_id']
        vehicle_id = mapping['vehicle_id']

        # Copy and rename infrastructure files
        infra_lidar_src = data_path / "infrastructure-side" / "velodyne" / f"{infra_id}.bin"
        infra_label_src = data_path / "infrastructure-side" / "label" / "virtuallidar" / f"{infra_id}.json"

        infra_lidar_dst = sync_path / "infrastructure-side" / "velodyne" / f"{sync_id}.bin"
        infra_label_dst = sync_path / "infrastructure-side" / "label" / "virtuallidar" / f"{sync_id}.json"

        infra_success = True
        if infra_lidar_src.exists():
            shutil.copy2(infra_lidar_src, infra_lidar_dst)
        else:
            print(f"   ❌ Missing infra LiDAR: {infra_lidar_src}")
            infra_success = False

        if infra_label_src.exists():
            shutil.copy2(infra_label_src, infra_label_dst)
        else:
            print(f"   ❌ Missing infra label: {infra_label_src}")
            infra_success = False

        # Copy and rename vehicle files
        vehicle_lidar_src = data_path / "vehicle-side" / "velodyne" / f"{vehicle_id}.bin"
        vehicle_label_src = data_path / "vehicle-side" / "label" / "camera" / f"{vehicle_id}.json"

        vehicle_lidar_dst = sync_path / "vehicle-side" / "velodyne" / f"{sync_id}.bin"
        vehicle_label_dst = sync_path / "vehicle-side" / "label" / "camera" / f"{sync_id}.json"

        vehicle_success = True
        if vehicle_lidar_src.exists():
            shutil.copy2(vehicle_lidar_src, vehicle_lidar_dst)
        else:
            print(f"   ❌ Missing vehicle LiDAR: {vehicle_lidar_src}")
            vehicle_success = False

        if vehicle_label_src.exists():
            shutil.copy2(vehicle_label_src, vehicle_label_dst)
        else:
            print(f"   ❌ Missing vehicle label: {vehicle_label_src}")
            vehicle_success = False

        if infra_success and vehicle_success:
            print(f"✅ Created synchronized sample {sync_id} (infra: {infra_id}, vehicle: {vehicle_id})")
            successful_samples += 1
        else:
            print(f"❌ Failed to create sample {sync_id}")

    print(f"\n🎉 Created {successful_samples} synchronized samples in {sync_path}")
    return sync_path

def test_synchronized_dataset(sync_path):
    """Test the synchronized dataset"""
    print("\n🧪 Testing Synchronized Dataset")
    print("=" * 50)

    from src.data import DAIRV2XDataset

    config = {
        'dataset': {
            'root_path': str(sync_path),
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
        print("🎉 SUCCESS! Synchronized dataset is working!")
        return True
    else:
        print("❌ Still no samples found in synchronized dataset!")
        return False

if __name__ == "__main__":
    sync_path = create_synchronized_dataset()
    success = test_synchronized_dataset(sync_path)

    if success:
        print("\n🚀 You can now run training with the synchronized dataset!")
        print(f"   Update your config to use: {sync_path}")
    else:
        print("\n❌ Synchronized dataset creation failed.")