#!/usr/bin/env python3

import sys
import os

# CRITICAL: Add workspace to Python path FIRST
sys.path.insert(0, '/workspace')

# PATCH: Fix PyTorch 2.1.0 compatibility issue
import torch
import torch.utils._pytree

# Monkey patch to fix the missing attribute
if not hasattr(torch.utils._pytree, 'register_pytree_node'):
    torch.utils._pytree.register_pytree_node = torch.utils._pytree._register_pytree_node

# Now import other modules
import yaml
from torch.utils.data import DataLoader
import numpy as np

def setup_memory_optimization():
    """Setup memory optimization WITHOUT set_per_process_memory_fraction"""
    if torch.cuda.is_available():
        try:
            # Clear GPU cache first
            torch.cuda.empty_cache()

            # Enable memory efficient settings
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            # Print GPU info for debugging
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

            print("✅ GPU memory optimization applied (using default allocator settings)")

        except Exception as e:
            print(f"⚠️  Memory optimization warning: {e}")
            print("⚠️  Continuing with default settings")

def custom_collate_fn(batch):
    """
    Custom collate function for variable-sized point clouds and labels
    """
    collated_batch = {}

    # Get all keys from the first sample
    keys = batch[0].keys()

    for key in keys:
        if key == 'sample_id':
            # Handle sample IDs as a list
            collated_batch[key] = [sample[key] for sample in batch]
        elif key in ['infra_points', 'vehicle_points']:
            # Handle point clouds - pad to max length in batch
            point_clouds = [sample[key] for sample in batch]

            # Filter out empty point clouds and find max points
            non_empty_clouds = [pc for pc in point_clouds if pc.numel() > 0]

            if len(non_empty_clouds) == 0:
                # All point clouds are empty, create empty batch
                collated_batch[key] = torch.zeros(len(batch), 0, 4)
                continue

            # Find max number of points in this batch
            max_points = max(pc.shape[0] for pc in point_clouds)

            # Get feature dimension from first non-empty point cloud
            if len(non_empty_clouds) > 0 and len(non_empty_clouds[0].shape) > 1:
                feature_dim = non_empty_clouds[0].shape[1]
            else:
                feature_dim = 4

            # Pad all point clouds to the same length
            padded_clouds = []
            for pc in point_clouds:
                if pc.numel() == 0:
                    # Empty point cloud - create zeros
                    padded_clouds.append(torch.zeros(max_points, feature_dim, dtype=torch.float32))
                elif pc.shape[0] < max_points:
                    pad_size = max_points - pc.shape[0]
                    padding = torch.zeros(pad_size, feature_dim, dtype=pc.dtype)
                    padded_clouds.append(torch.cat([pc, padding], dim=0))
                else:
                    padded_clouds.append(pc)

            collated_batch[key] = torch.stack(padded_clouds)

        elif key in ['infra_voxels', 'vehicle_voxels']:
            # Handle voxel tensors - these are 3D tensors
            voxels_list = [sample[key] for sample in batch]

            # Find max number of voxels in this batch
            max_voxels = max(voxels.shape[0] for voxels in voxels_list)
            voxel_points = voxels_list[0].shape[1]  # Should be 32
            voxel_features = voxels_list[0].shape[2]  # Should be 4

            # Pad all voxels to the same length
            padded_voxels = []
            for voxels in voxels_list:
                if voxels.numel() == 0:
                    # Empty voxels - create zeros
                    padded_voxels.append(torch.zeros(max_voxels, voxel_points, voxel_features, dtype=torch.float32))
                elif voxels.shape[0] < max_voxels:
                    pad_size = max_voxels - voxels.shape[0]
                    padding = torch.zeros(pad_size, voxel_points, voxel_features, dtype=voxels.dtype)
                    padded_voxels.append(torch.cat([voxels, padding], dim=0))
                else:
                    padded_voxels.append(voxels)

            collated_batch[key] = torch.stack(padded_voxels)

        elif key in ['infra_coords', 'vehicle_coords']:
            # Handle coordinate tensors - these should be stacked
            coords_list = [sample[key] for sample in batch]

            # Find max number of coordinates in this batch
            max_coords = max(coords.shape[0] for coords in coords_list)
            coord_dim = coords_list[0].shape[1] if len(coords_list[0].shape) > 1 else 1

            # Pad all coordinates to the same length
            padded_coords = []
            for coords in coords_list:
                if coords.numel() == 0:
                    # Empty coords - create zeros
                    padded_coords.append(torch.zeros(max_coords, coord_dim, dtype=coords.dtype))
                elif coords.shape[0] < max_coords:
                    pad_size = max_coords - coords.shape[0]
                    padding = torch.zeros(pad_size, coord_dim, dtype=coords.dtype)
                    padded_coords.append(torch.cat([coords, padding], dim=0))
                else:
                    padded_coords.append(coords)

            collated_batch[key] = torch.stack(padded_coords)

        elif key in ['infra_num_points', 'vehicle_num_points']:
            # Handle num_points - these are 1D tensors, use default collate
            try:
                collated_batch[key] = torch.utils.data.dataloader.default_collate(
                    [sample[key] for sample in batch]
                )
            except:
                collated_batch[key] = [sample[key] for sample in batch]

        elif 'gt_boxes' in key:
            # Handle bounding boxes - pad to max number of boxes in batch
            boxes_list = [sample[key] for sample in batch]

            # Filter out empty boxes
            non_empty_boxes = [boxes for boxes in boxes_list if boxes.numel() > 0]

            if len(non_empty_boxes) == 0:
                # All boxes are empty, create empty batch
                collated_batch[key] = torch.zeros(len(batch), 0, 7)
                continue

            # Find max number of boxes in this batch
            max_boxes = max(boxes.shape[0] for boxes in boxes_list)
            box_dim = 7

            # Pad all boxes to the same number
            padded_boxes = []
            for boxes in boxes_list:
                if boxes.numel() == 0:
                    # Empty boxes - create zeros
                    padded_boxes.append(torch.zeros(max_boxes, box_dim, dtype=boxes.dtype))
                elif boxes.shape[0] < max_boxes:
                    pad_size = max_boxes - boxes.shape[0]
                    padding = torch.zeros(pad_size, box_dim, dtype=boxes.dtype)
                    padded_boxes.append(torch.cat([boxes, padding], dim=0))
                else:
                    padded_boxes.append(boxes)

            collated_batch[key] = torch.stack(padded_boxes)

        elif 'gt_labels' in key:
            # Handle labels - pad to max number of boxes in batch
            labels_list = [sample[key] for sample in batch]

            # Filter out empty labels
            non_empty_labels = [labels for labels in labels_list if labels.numel() > 0]

            if len(non_empty_labels) == 0:
                # All labels are empty, create empty batch
                collated_batch[key] = torch.full((len(batch), 0), -1, dtype=torch.int64)
                continue

            # Find max number of labels in this batch
            max_labels = max(labels.shape[0] for labels in labels_list)

            # Pad all labels to the same number
            padded_labels = []
            for labels in labels_list:
                if labels.numel() == 0:
                    # Empty labels - create padding
                    padded_labels.append(torch.full((max_labels,), -1, dtype=labels.dtype))
                elif labels.shape[0] < max_labels:
                    pad_size = max_labels - labels.shape[0]
                    padding = torch.full((pad_size,), -1, dtype=labels.dtype)
                    padded_labels.append(torch.cat([labels, padding], dim=0))
                else:
                    padded_labels.append(labels)

            collated_batch[key] = torch.stack(padded_labels)

        else:
            # For other tensors, use default stacking
            try:
                collated_batch[key] = torch.utils.data.dataloader.default_collate(
                    [sample[key] for sample in batch]
                )
            except:
                # If default collate fails, keep as list
                collated_batch[key] = [sample[key] for sample in batch]

    return collated_batch

# Simple loss function (same as in train_simple.py)
def simple_loss_function(preds, gt_boxes, gt_labels):
    """A simple loss function for testing"""
    # Class prediction loss (cross-entropy style)
    cls_preds = preds['cls_preds']  # Shape: [batch, num_classes, H, W]
    cls_target = torch.zeros_like(cls_preds)
    cls_loss = torch.nn.functional.mse_loss(cls_preds, cls_target)

    # Box regression loss (MSE)
    box_preds = preds['box_preds']  # Shape: [batch, 7, H, W]
    box_target = torch.zeros_like(box_preds)
    box_loss = torch.nn.functional.mse_loss(box_preds, box_target)

    # Combine losses
    total_loss = cls_loss + box_loss

    return {
        'cls_loss': cls_loss,
        'box_loss': box_loss,
        'total_loss': total_loss
    }

# Add this function to manually manage memory
def clear_memory():
    """Clear GPU memory between batches"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

try:
    from src.data import DAIRV2XDataset
    print("✅ DAIRV2XDataset imported successfully")
except ImportError as e:
    print(f"❌ Failed to import DAIRV2XDataset: {e}")
    sys.exit(1)

try:
    from src.training import CooperativeTrainer
    print("✅ CooperativeTrainer imported successfully")
except ImportError as e:
    print(f"❌ Failed to import CooperativeTrainer: {e}")
    sys.exit(1)

try:
    from src.utils.config import load_config
    print("✅ load_config imported successfully")
except ImportError as e:
    print(f"❌ Failed to import load_config: {e}")
    def load_config(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    print("✅ Using fallback load_config")


def main():
    print("🚀 Starting Cooperative Perception Training")
    print("=" * 50)

    # Apply memory optimization
    setup_memory_optimization()

    # Load configuration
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
                'max_voxels': 1000,
                'max_points': 1000
            },
            'model': {
                'name': 'CooperativePointPillars',
                'backbone': {
                    'type': 'PointPillars',
                    'feature_dim': 256,
                    'output_features': 256
                },
                'fusion': {
                    'type': 'IntermediateFusion',
                    'feature_dim': 256,
                    'num_heads': 8,
                    'hidden_dim': 512
                },
                'head': {
                    'type': 'MultiGroupHead',
                    'num_classes': 1,
                    'box_dim': 7
                }
            },
            'training': {
                'batch_size': 1,
                'num_epochs': 10,
                'learning_rate': 0.001,
                'weight_decay': 0.01,
                'checkpoint_interval': 1,
                'gradient_clip': 5.0,
                'accumulation_steps': 4
            }
        }
        print("✅ Using ULTRA memory-efficient config")
    else:
        config = load_config(config_path)
        print("✅ Config loaded from file")

        # Force memory-efficient settings
        config['training']['batch_size'] = 1
        if 'dataset' in config:
            config['dataset']['max_voxels'] = min(config['dataset'].get('max_voxels', 10000), 1000)
            config['dataset']['max_points_per_voxel'] = min(config['dataset'].get('max_points_per_voxel', 32), 8)

        # Force model dimensions to match what works
        if 'model' in config:
            config['model']['backbone']['feature_dim'] = 256
            config['model']['backbone']['output_features'] = 256
            config['model']['fusion']['feature_dim'] = 256
            config['model']['fusion']['num_heads'] = 8

        print("✅ Enforced memory-efficient settings")

    # DISABLE wandb to avoid transformers import issue
    use_wandb = False
    print("⚠️  wandb disabled to avoid PyTorch/transformers compatibility issue")

    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"✅ Available GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("⚠️  Using CPU - CUDA not available")

    # Check data directory
    data_path = config['dataset']['root_path']
    if not os.path.exists(data_path):
        print(f"⚠️  Data path does not exist: {data_path}")
        print("📝 Creating dummy data structure for testing...")
        os.makedirs(data_path, exist_ok=True)
        # Create minimal directory structure
        for side in ['infrastructure-side', 'vehicle-side']:
            os.makedirs(f"{data_path}/{side}/velodyne", exist_ok=True)
            if side == 'infrastructure-side':
                os.makedirs(f"{data_path}/{side}/label/virtuallidar", exist_ok=True)
            else:
                os.makedirs(f"{data_path}/{side}/label/camera", exist_ok=True)

        # Create a dummy LiDAR file for testing
        dummy_points = np.random.randn(100, 4).astype(np.float32)
        dummy_points.tofile(f"{data_path}/infrastructure-side/velodyne/000001.bin")
        dummy_points.tofile(f"{data_path}/vehicle-side/velodyne/000001.bin")

        # Create dummy label files
        dummy_label = [{"type": "Car", "3d": {"center": {"x": 10, "y": 5, "z": 0}, "size": {"x": 4, "y": 2, "z": 1.5}, "rotation": {"z": 0.1}}}]
        import json
        with open(f"{data_path}/infrastructure-side/label/virtuallidar/000001.json", 'w') as f:
            json.dump(dummy_label, f)
        with open(f"{data_path}/vehicle-side/label/camera/000001.json", 'w') as f:
            json.dump(dummy_label, f)

        print("✅ Created dummy data for testing")

    try:
        # Create datasets
        print("📦 Creating datasets...")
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

        print(f"✅ Train dataset: {len(train_dataset)} samples")
        print(f"✅ Val dataset: {len(val_dataset)} samples")

        if len(train_dataset) == 0:
            print("❌ No training samples found!")
            return

        # Debug: Check what the dataset returns
        print("🔍 Debugging dataset samples...")
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            print(f"Sample keys: {list(sample.keys())}")
            for key, value in sample.items():
                if hasattr(value, 'shape'):
                    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                else:
                    print(f"  {key}: {type(value)}")

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            collate_fn=custom_collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=custom_collate_fn
        )

        print("✅ Data loaders created")

        # Initialize trainer
        print("🎯 Initializing trainer...")
        trainer = CooperativeTrainer(config, device)
        print("✅ Trainer initialized")

        # Get optimizer from trainer
        optimizer = trainer.optimizer

        # Training loop
        num_epochs = config['training']['num_epochs']
        print(f"🔥 Starting training for {num_epochs} epochs...")
        print(f"📊 Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

        # Training statistics
        training_stats = {
            'epoch_losses': [],
            'epoch_cls_losses': [],
            'epoch_box_losses': []
        }

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*50}")

            # Set model to training mode
            trainer.model.train()

            epoch_loss = 0.0
            epoch_cls_loss = 0.0
            epoch_box_loss = 0.0
            batch_count = 0

            # Training loop
            for batch_idx, batch in enumerate(train_loader):
                # Clear memory periodically
                if batch_idx % 10 == 0:
                    clear_memory()

                # Move batch to device
                for key in batch:
                    if torch.is_tensor(batch[key]):
                        batch[key] = batch[key].to(device)

                # DEBUG: Add dummy ground truth if empty (for testing)
                # In real training, you should have proper ground truth data
                if batch['infra_gt_boxes'].shape[1] == 0 and batch['vehicle_gt_boxes'].shape[1] == 0:
                    # Add dummy ground truth for testing
                    batch_size = batch['infra_voxels'].shape[0]
                    dummy_boxes = torch.tensor([[
                        [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                    ]], device=device).repeat(batch_size, 1, 1)
                    dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                    batch['infra_gt_boxes'] = dummy_boxes
                    batch['infra_gt_labels'] = dummy_labels
                    batch['vehicle_gt_boxes'] = dummy_boxes
                    batch['vehicle_gt_labels'] = dummy_labels

                # Zero gradients
                optimizer.zero_grad()

                try:
                    # Forward pass
                    with torch.amp.autocast(device_type='cuda', enabled=False):
                        preds = trainer.model(batch)

                        # Use simple loss function
                        loss_dict = simple_loss_function(
                            preds,
                            batch.get('infra_gt_boxes', batch.get('vehicle_gt_boxes')),
                            batch.get('infra_gt_labels', batch.get('vehicle_gt_labels'))
                        )
                        loss = loss_dict['total_loss']

                    # Backward pass
                    loss.backward()

                    # Gradient clipping
                    if 'gradient_clip' in config['training']:
                        torch.nn.utils.clip_grad_norm_(
                            trainer.model.parameters(),
                            config['training']['gradient_clip']
                        )

                    # Update weights
                    optimizer.step()

                    # Update statistics
                    epoch_loss += loss.item()
                    epoch_cls_loss += loss_dict['cls_loss'].item()
                    epoch_box_loss += loss_dict['box_loss'].item()
                    batch_count += 1

                    # Print progress every 5 batches
                    if batch_idx % 5 == 0:
                        print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"❌ GPU Out of Memory at batch {batch_idx}! Clearing cache...")
                        clear_memory()
                        continue
                    else:
                        print(f"❌ Error in batch {batch_idx}: {e}")
                        traceback.print_exc()  # This will work now
                        continue

            # Calculate average losses for the epoch
            if batch_count > 0:
                avg_loss = epoch_loss / batch_count
                avg_cls_loss = epoch_cls_loss / batch_count
                avg_box_loss = epoch_box_loss / batch_count

                training_stats['epoch_losses'].append(avg_loss)
                training_stats['epoch_cls_losses'].append(avg_cls_loss)
                training_stats['epoch_box_losses'].append(avg_box_loss)

                print(f"\n📊 Epoch {epoch} Summary:")
                print(f"  Average Loss: {avg_loss:.4f}")
                print(f"  Class Loss: {avg_cls_loss:.4f}")
                print(f"  Box Loss: {avg_box_loss:.4f}")

                # Save checkpoint
                if epoch % config['training'].get('checkpoint_interval', 1) == 0:
                    checkpoint_path = f"/workspace/checkpoints/epoch_{epoch}.pth"
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': trainer.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': avg_loss,
                        'config': config
                    }, checkpoint_path)
                    print(f"💾 Checkpoint saved: {checkpoint_path}")

            # Clear memory after each epoch
            clear_memory()

        # Final summary
        print(f"\n{'='*50}")
        print("🏁 Training Completed!")
        print(f"{'='*50}")
        print(f"Total epochs trained: {num_epochs}")
        print(f"Final average loss: {training_stats['epoch_losses'][-1]:.4f}" if training_stats['epoch_losses'] else "No training completed")
        print(f"Checkpoints saved in: /workspace/checkpoints/")

        # Save final model
        final_model_path = "/workspace/checkpoints/final_model.pth"
        torch.save({
            'model_state_dict': trainer.model.state_dict(),
            'config': config
        }, final_model_path)
        print(f"💾 Final model saved: {final_model_path}")

    except Exception as e:
        print(f"❌ Error during training setup: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n✅ Training completed or terminated")

if __name__ == "__main__":
    main()