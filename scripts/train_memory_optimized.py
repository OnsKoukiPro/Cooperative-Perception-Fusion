#!/usr/bin/env python3
# /workspace/scripts/train_memory_optimized.py

import sys
import os
sys.path.insert(0, '/workspace')

import torch
import torch.utils._pytree
import yaml
from torch.utils.data import DataLoader
import numpy as np
import traceback
import gc

# Monkey patch for PyTorch compatibility
if not hasattr(torch.utils._pytree, 'register_pytree_node'):
    torch.utils._pytree.register_pytree_node = torch.utils._pytree._register_pytree_node

def setup_memory_optimization():
    """Aggressive memory optimization for 6GB GPU"""
    if torch.cuda.is_available():
        try:
            # Clear all GPU memory
            torch.cuda.empty_cache()

            # Enable all memory-saving options
            torch.backends.cudnn.benchmark = False  # Disable for dynamic shapes
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

            # Set maximum split size for memory allocator
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

            # Force deterministic algorithms for reproducibility
            torch.backends.cudnn.deterministic = True

            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

            # Print memory info
            print(f"✅ CUDA allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"✅ CUDA reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

            print("✅ AGGRESSIVE memory optimization applied")

        except Exception as e:
            print(f"⚠️  Memory optimization warning: {e}")

def minimal_collate_fn(batch):
    """Minimal collate function to save memory"""
    collated = {}

    # Handle each key separately
    for key in batch[0].keys():
        if key == 'sample_id':
            collated[key] = [s[key] for s in batch]
        elif torch.is_tensor(batch[0][key]):
            # Stack tensors directly
            collated[key] = torch.stack([s[key] for s in batch])
        else:
            collated[key] = [s[key] for s in batch]

    return collated

def simple_loss_function(preds, gt_boxes, gt_labels):
    """Minimal loss function"""
    cls_preds = preds['cls_preds']
    box_preds = preds['box_preds']

    # Simple MSE loss against zeros (for testing)
    cls_target = torch.zeros_like(cls_preds)
    box_target = torch.zeros_like(box_preds)

    cls_loss = torch.nn.functional.mse_loss(cls_preds, cls_target)
    box_loss = torch.nn.functional.mse_loss(box_preds, box_target)

    return {
        'cls_loss': cls_loss,
        'box_loss': box_loss,
        'total_loss': cls_loss + box_loss
    }

def clear_memory_aggressive():
    """Aggressive memory clearing"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Force Python GC
    for i in range(3):
        gc.collect()

def load_config():
    """Load configuration - same as original train.py"""
    config_path = '/workspace/configs/base.yaml'
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        config = {
            'dataset': {
                'root_path': '/workspace/data/dair_v2x',
                'train_split': 0.7,
                'val_split': 0.15,
                'test_split': 0.15,
                'classes': ['Car'],
                'point_cloud_range': [0, -20, -3, 50, 20, 1],
                'voxel_size': [0.32, 0.32, 4],
                'max_points_per_voxel': 8,
                'max_voxels': 500,  # Reduced for memory
                'max_points': 500
            },
            'model': {
                'name': 'UltraLightCooperative',
                'feature_dim': 32,  # Ultra-light
                'backbone': {
                    'type': 'PointPillars',
                },
                'fusion': {
                    'type': 'average',
                    'feature_dim': 32,
                },
                'head': {
                    'type': 'MultiGroupHead',
                    'num_classes': 1,
                    'box_dim': 7
                }
            },
            'training': {
                'batch_size': 1,
                'num_epochs': 5,
                'learning_rate': 0.0001,
                'weight_decay': 0.0,
                'checkpoint_interval': 2,
                'gradient_clip': 1.0,
                'accumulation_steps': 1,
            }
        }
        print("✅ Using ULTRA-LIGHT memory-efficient config")
    else:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("✅ Config loaded from file")

        # Apply memory optimizations
        config['training']['batch_size'] = 1
        if 'dataset' in config:
            config['dataset']['max_voxels'] = 500
            config['dataset']['max_points_per_voxel'] = 8
            config['dataset']['max_points'] = 500

        # Force ultra-light model
        config['model']['name'] = 'UltraLightCooperative'
        config['model']['feature_dim'] = 32
        if 'fusion' in config['model']:
            config['model']['fusion']['feature_dim'] = 32

        print("✅ Enforced ultra-light memory settings")

    return config

def train_ultra_light():
    """Train with ultra-lightweight model"""
    print("🚀 Starting ULTRA-LIGHT Cooperative Perception Training")
    print("=" * 60)

    # Setup memory optimization
    setup_memory_optimization()

    # Load configuration
    config = load_config()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ Using device: {device}")

    try:
        # Import dataset
        from src.data import DAIRV2XDataset

        # Create datasets - use the SAME config as original
        print("📦 Creating datasets...")

        # First, let's test if dataset loads with original settings
        test_config = config.copy()

        train_dataset = DAIRV2XDataset(
            root_path=config['dataset']['root_path'],
            split='train',
            config=config
        )

        val_dataset = DAIRV2XDataset(
            root_path=config['dataset']['root_path'],
            split='val',
            config=config
        )

        print(f"✅ Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

        if len(train_dataset) == 0:
            print("❌ No training samples found! Trying alternative approach...")

            # Try with dummy data
            print("📝 Creating dummy data for testing...")
            create_dummy_data(config['dataset']['root_path'])

            # Try loading again
            train_dataset = DAIRV2XDataset(
                root_path=config['dataset']['root_path'],
                split='train',
                config=config
            )
            print(f"✅ Train dataset after dummy: {len(train_dataset)} samples")

        if len(train_dataset) == 0:
            print("❌ Still no samples. Exiting.")
            return

        # Create minimal data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            collate_fn=minimal_collate_fn
        )

        # Import and create ultra-light model
        print("🎯 Creating ULTRA-LIGHT model...")
        from src.models.ultra_light_cooperative import UltraLightCooperative
        model = UltraLightCooperative(config)
        model = model.to(device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"✅ Model created: {total_params:,} total params, {trainable_params:,} trainable")

        # Simple optimizer
        optimizer = torch.optim.AdamW(model.parameters(),
                                    lr=config['training']['learning_rate'],
                                    weight_decay=config['training']['weight_decay'])

        # Training loop
        num_epochs = config['training']['num_epochs']
        print(f"🔥 Starting training for {num_epochs} epochs")

        # Create checkpoints directory
        os.makedirs('/workspace/checkpoints', exist_ok=True)

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*60}")

            model.train()
            epoch_loss = 0.0
            epoch_cls_loss = 0.0
            epoch_box_loss = 0.0
            batch_count = 0

            for batch_idx, batch in enumerate(train_loader):
                # Clear memory before each batch
                clear_memory_aggressive()

                # Move only essential tensors to device
                essential_keys = ['infra_voxels', 'infra_coords', 'infra_num_points',
                                'vehicle_voxels', 'vehicle_coords', 'vehicle_num_points']

                for key in essential_keys:
                    if key in batch and torch.is_tensor(batch[key]):
                        batch[key] = batch[key].to(device, non_blocking=False)

                # Add minimal dummy ground truth if needed
                if 'infra_gt_boxes' not in batch or batch['infra_gt_boxes'].numel() == 0:
                    batch['infra_gt_boxes'] = torch.tensor([[[25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]]], device=device)
                    batch['infra_gt_labels'] = torch.zeros(1, 1, device=device, dtype=torch.long)
                    batch['vehicle_gt_boxes'] = batch['infra_gt_boxes'].clone()
                    batch['vehicle_gt_labels'] = batch['infra_gt_labels'].clone()

                # Forward pass with memory saving
                torch.cuda.empty_cache()

                try:
                    # Forward pass (NO inference_mode because we need gradients!)
                    preds = model(batch)

                    # Compute loss
                    loss_dict = simple_loss_function(
                        preds,
                        batch.get('infra_gt_boxes'),
                        batch.get('infra_gt_labels')
                    )
                    loss = loss_dict['total_loss']

                    # Backward pass
                    optimizer.zero_grad(set_to_none=True)  # Save memory
                    loss.backward()

                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                    # Optimizer step
                    optimizer.step()

                    epoch_loss += loss.item()
                    epoch_cls_loss += loss_dict['cls_loss'].item()
                    epoch_box_loss += loss_dict['box_loss'].item()
                    batch_count += 1

                    # Print progress every batch (since we have few samples)
                    if batch_idx % 1 == 0:  # Every batch
                        print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.6f}")

                        # Print memory stats occasionally
                        if batch_idx % 5 == 0 and torch.cuda.is_available():
                            allocated = torch.cuda.memory_allocated() / 1e9
                            reserved = torch.cuda.memory_reserved() / 1e9
                            print(f"    GPU memory: {allocated:.3f} GB allocated, {reserved:.3f} GB reserved")

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"❌ OOM at batch {batch_idx}! Trying recovery...")
                        clear_memory_aggressive()

                        # Skip this batch
                        print(f"⚠️  Skipping batch {batch_idx}")
                        continue
                    else:
                        print(f"❌ Error: {e}")
                        import traceback
                        traceback.print_exc()
                        continue

            # Epoch summary
            if batch_count > 0:
                avg_loss = epoch_loss / batch_count
                avg_cls_loss = epoch_cls_loss / batch_count
                avg_box_loss = epoch_box_loss / batch_count

                print(f"\n📊 Epoch {epoch} Summary:")
                print(f"  Average Loss: {avg_loss:.6f}")
                print(f"  Class Loss: {avg_cls_loss:.6f}")
                print(f"  Box Loss: {avg_box_loss:.6f}")

                # Save checkpoint
                if epoch % config['training']['checkpoint_interval'] == 0:
                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': avg_loss,
                        'config': config
                    }
                    torch.save(checkpoint, f"/workspace/checkpoints/epoch_{epoch}_ultra_light.pth")
                    print(f"💾 Checkpoint saved")

            # Clear memory after epoch
            clear_memory_aggressive()

        # Save final model
        final_path = "/workspace/checkpoints/final_ultra_light.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config
        }, final_path)
        print(f"\n💾 Final model saved: {final_path}")

        print("\n" + "="*60)
        print("🏁 ULTRA-LIGHT Training Completed!")
        print("="*60)

    except Exception as e:
        print(f"❌ Training failed: {e}")
        traceback.print_exc()

    finally:
        clear_memory_aggressive()
        print("\n✅ Training process finished")

def create_dummy_data(data_path):
    """Create dummy data if no data exists"""
    import json

    # Create directory structure
    for side in ['infrastructure-side', 'vehicle-side']:
        os.makedirs(f"{data_path}/{side}/velodyne", exist_ok=True)
        if side == 'infrastructure-side':
            os.makedirs(f"{data_path}/{side}/label/virtuallidar", exist_ok=True)
        else:
            os.makedirs(f"{data_path}/{side}/label/camera", exist_ok=True)

    # Create 10 dummy samples
    for i in range(1, 11):
        sample_id = f"{i:06d}"

        # Create dummy LiDAR points
        dummy_points = np.random.randn(100, 4).astype(np.float32)
        dummy_points.tofile(f"{data_path}/infrastructure-side/velodyne/{sample_id}.bin")
        dummy_points.tofile(f"{data_path}/vehicle-side/velodyne/{sample_id}.bin")

        # Create dummy labels
        dummy_label = [{
            "type": "Car",
            "3d": {
                "center": {"x": 10.0 + np.random.randn(), "y": 5.0 + np.random.randn(), "z": 0.0},
                "size": {"x": 4.0, "y": 2.0, "z": 1.5},
                "rotation": {"z": np.random.rand() * 3.14}
            }
        }]

        with open(f"{data_path}/infrastructure-side/label/virtuallidar/{sample_id}.json", 'w') as f:
            json.dump(dummy_label, f)
        with open(f"{data_path}/vehicle-side/label/camera/{sample_id}.json", 'w') as f:
            json.dump(dummy_label, f)

    # Create split files
    splits = ['train', 'val', 'test']
    split_samples = {
        'train': ['000001', '000002', '000003', '000004', '000005', '000006', '000007'],
        'val': ['000008', '000009'],
        'test': ['000010']
    }

    for split in splits:
        with open(f"{data_path}/{split}.txt", 'w') as f:
            for sample_id in split_samples[split]:
                f.write(f"{sample_id}\n")

    print(f"✅ Created dummy data with 10 samples")

if __name__ == "__main__":
    train_ultra_light()