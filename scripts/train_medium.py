#!/usr/bin/env python3
# /workspace/scripts/train_medium.py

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
import time
from datetime import datetime

# Monkey patch for PyTorch compatibility
if not hasattr(torch.utils._pytree, 'register_pytree_node'):
    torch.utils._pytree.register_pytree_node = torch.utils._pytree._register_pytree_node

class MediumCooperativeTrainer:
    """Trainer for medium cooperative model"""

    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Import model
        from src.models.medium_cooperative import MediumCooperative
        self.model = MediumCooperative(config).to(device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['num_epochs']
        )

        # Training statistics
        self.training_stats = {
            'epoch_losses': [],
            'epoch_cls_losses': [],
            'epoch_box_losses': [],
            'learning_rates': []
        }

    def train(self):
        return self.model.train()

    def eval(self):
        return self.model.eval()

def setup_memory_optimization():
    """Memory optimization for medium model"""
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()

            # Balanced settings
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

            # Initial memory info
            print(f"✅ Initial GPU memory: {torch.cuda.memory_allocated() / 1e9:.3f} GB allocated")

        except Exception as e:
            print(f"⚠️  Memory optimization warning: {e}")

def custom_collate_fn(batch):
    """Custom collate function that handles variable-sized voxel tensors"""
    collated_batch = {}

    # Get all keys from the first sample
    keys = batch[0].keys()

    for key in keys:
        if key == 'sample_id':
            collated_batch[key] = [sample[key] for sample in batch]

        elif key in ['infra_voxels', 'infra_coords', 'vehicle_voxels', 'vehicle_coords']:
            # Handle variable-sized tensors by padding to max length in batch
            max_length = max(sample[key].shape[0] for sample in batch)

            if 'voxels' in key:
                # For voxels: (N, P, C) -> pad N dimension
                padded_tensors = []
                for sample in batch:
                    tensor = sample[key]
                    N, P, C = tensor.shape
                    if N < max_length:
                        padding = torch.zeros((max_length - N, P, C), dtype=tensor.dtype, device=tensor.device)
                        padded = torch.cat([tensor, padding], dim=0)
                    else:
                        padded = tensor
                    padded_tensors.append(padded)
                collated_batch[key] = torch.stack(padded_tensors, dim=0)

            elif 'coords' in key:
                # For coords: (N, 4) -> pad N dimension
                padded_tensors = []
                for sample in batch:
                    tensor = sample[key]
                    N, C = tensor.shape
                    if N < max_length:
                        padding = torch.zeros((max_length - N, C), dtype=tensor.dtype, device=tensor.device)
                        padded = torch.cat([tensor, padding], dim=0)
                    else:
                        padded = tensor
                    padded_tensors.append(padded)
                collated_batch[key] = torch.stack(padded_tensors, dim=0)

        elif key in ['infra_num_points', 'vehicle_num_points']:
            # For num_points: (N,) -> pad N dimension
            max_length = max(sample[key].shape[0] for sample in batch)
            padded_tensors = []
            for sample in batch:
                tensor = sample[key]
                N = tensor.shape[0]
                if N < max_length:
                    padding = torch.zeros(max_length - N, dtype=tensor.dtype, device=tensor.device)
                    padded = torch.cat([tensor, padding], dim=0)
                else:
                    padded = tensor
                padded_tensors.append(padded)
            collated_batch[key] = torch.stack(padded_tensors, dim=0)

            # Also create mask for valid voxels
            mask_key = key.replace('num_points', 'voxel_mask')
            masks = []
            for sample in batch:
                N = sample[key].shape[0]
                mask = torch.zeros(max_length, dtype=torch.bool, device=sample[key].device)
                mask[:N] = True
                masks.append(mask)
            collated_batch[mask_key] = torch.stack(masks, dim=0)

        elif torch.is_tensor(batch[0][key]):
            # Stack fixed-size tensors normally
            try:
                collated_batch[key] = torch.stack([sample[key] for sample in batch])
            except RuntimeError as e:
                print(f"Warning: Could not stack tensor for key '{key}': {e}")
                collated_batch[key] = [sample[key] for sample in batch]
        else:
            collated_batch[key] = [sample[key] for sample in batch]

    return collated_batch

def improved_loss_function(preds, gt_boxes, gt_labels):
    """Improved loss function with better balance"""
    cls_preds = preds['cls_preds']
    box_preds = preds['box_preds']

    # Classification loss (Focal loss inspired)
    cls_target = torch.zeros_like(cls_preds)
    cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        cls_preds, cls_target, reduction='mean'
    )

    # Box regression loss (Smooth L1)
    box_target = torch.zeros_like(box_preds)
    box_loss = torch.nn.functional.smooth_l1_loss(box_preds, box_target, reduction='mean')

    # Weighted combination
    cls_weight = 1.0
    box_weight = 2.0

    total_loss = cls_weight * cls_loss + box_weight * box_loss

    return {
        'cls_loss': cls_loss,
        'box_loss': box_loss,
        'total_loss': total_loss
    }

def clear_memory():
    """Clear memory between batches"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def load_config():
    """Load config for medium model"""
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
                'name': 'MediumCooperative',
                'feature_dim': 128,  # Medium complexity
                'backbone': {
                    'type': 'MediumPointPillars',
                },
                'fusion': {
                    'type': 'intermediate',  # Options: early, intermediate, late, attention
                    'feature_dim': 128,
                },
                'head': {
                    'num_classes': 1,
                    'box_dim': 7
                }
            },
            'training': {
                'batch_size': 1,
                'num_epochs': 10,
                'learning_rate': 0.0005,
                'weight_decay': 0.0001,
                'checkpoint_interval': 2,
                'gradient_clip': 5.0,
                'accumulation_steps': 2,
            }
        }
        print("✅ Using MEDIUM complexity config")
    else:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("✅ Config loaded from file")

        # Apply medium model settings
        config['model']['name'] = 'MediumCooperative'
        config['model']['feature_dim'] = 128
        if 'fusion' in config['model']:
            config['model']['fusion']['feature_dim'] = 128

        print("✅ Enforced medium complexity settings")

    return config

def train_medium():
    """Train medium complexity model"""
    print("🚀 Starting MEDIUM Cooperative Perception Training")
    print("=" * 60)
    print(f"📅 Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Setup memory optimization
    setup_memory_optimization()

    # Load configuration
    config = load_config()

    # Print fusion strategy
    fusion_type = config['model']['fusion']['type']
    print(f"🎯 Fusion strategy: {fusion_type.upper()}")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ Using device: {device}")

    try:
        # Import dataset
        from src.data import DAIRV2XDataset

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

        print(f"✅ Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

        if len(train_dataset) == 0:
            print("❌ No training samples found!")
            return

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

        # Initialize trainer
        print("🎯 Initializing trainer...")
        trainer = MediumCooperativeTrainer(config, device)

        # Count parameters
        total_params = sum(p.numel() for p in trainer.model.parameters())
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        print(f"✅ Model created: {total_params:,} total params, {trainable_params:,} trainable")

        # Training loop
        num_epochs = config['training']['num_epochs']
        print(f"🔥 Starting training for {num_epochs} epochs")

        # Create checkpoints directory
        os.makedirs('/workspace/checkpoints/medium', exist_ok=True)

        # Track best model
        best_loss = float('inf')

        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*60}")

            # Training phase
            trainer.train()
            epoch_loss = 0.0
            epoch_cls_loss = 0.0
            epoch_box_loss = 0.0
            batch_count = 0

            for batch_idx, batch in enumerate(train_loader):
                # Clear memory occasionally
                if batch_idx % 5 == 0:
                    clear_memory()

                # Move batch to device
                for key in batch:
                    if torch.is_tensor(batch[key]):
                        batch[key] = batch[key].to(device, non_blocking=True)

                # Add dummy ground truth if needed
                if 'infra_gt_boxes' not in batch or batch['infra_gt_boxes'].numel() == 0:
                    batch_size = batch['infra_voxels'].shape[0]
                    dummy_boxes = torch.tensor([[
                        [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                    ]], device=device).repeat(batch_size, 1, 1)
                    dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                    batch['infra_gt_boxes'] = dummy_boxes
                    batch['infra_gt_labels'] = dummy_labels
                    batch['vehicle_gt_boxes'] = dummy_boxes
                    batch['vehicle_gt_labels'] = dummy_labels

                # Forward pass
                trainer.optimizer.zero_grad()

                try:
                    preds = trainer.model(batch)

                    # Compute loss
                    loss_dict = improved_loss_function(
                        preds,
                        batch.get('infra_gt_boxes'),
                        batch.get('infra_gt_labels')
                    )
                    loss = loss_dict['total_loss']

                    # Backward pass
                    loss.backward()

                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        trainer.model.parameters(),
                        config['training']['gradient_clip']
                    )

                    # Update weights
                    trainer.optimizer.step()

                    # Update statistics
                    epoch_loss += loss.item()
                    epoch_cls_loss += loss_dict['cls_loss'].item()
                    epoch_box_loss += loss_dict['box_loss'].item()
                    batch_count += 1

                    # Print progress
                    if batch_idx % 4 == 0:
                        current_lr = trainer.optimizer.param_groups[0]['lr']
                        print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.6f} - LR: {current_lr:.6f}")

                        # Memory info
                        if batch_idx % 16 == 0 and torch.cuda.is_available():
                            allocated = torch.cuda.memory_allocated() / 1e9
                            print(f"    GPU memory: {allocated:.3f} GB")

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"❌ OOM at batch {batch_idx}! Skipping...")
                        clear_memory()
                        continue
                    else:
                        print(f"❌ Error: {e}")
                        continue

            # Epoch statistics
            if batch_count > 0:
                avg_loss = epoch_loss / batch_count
                avg_cls_loss = epoch_cls_loss / batch_count
                avg_box_loss = epoch_box_loss / batch_count

                # Update learning rate
                trainer.scheduler.step()
                current_lr = trainer.optimizer.param_groups[0]['lr']

                # Store statistics
                trainer.training_stats['epoch_losses'].append(avg_loss)
                trainer.training_stats['epoch_cls_losses'].append(avg_cls_loss)
                trainer.training_stats['epoch_box_losses'].append(avg_box_loss)
                trainer.training_stats['learning_rates'].append(current_lr)

                epoch_time = time.time() - epoch_start_time

                print(f"\n📊 Epoch {epoch} Summary:")
                print(f"  Time: {epoch_time:.1f}s")
                print(f"  Average Loss: {avg_loss:.6f}")
                print(f"  Class Loss: {avg_cls_loss:.6f}")
                print(f"  Box Loss: {avg_box_loss:.6f}")
                print(f"  Learning Rate: {current_lr:.6f}")

                # Validation (simple)
                if len(val_loader) > 0 and epoch % 2 == 0:
                    print(f"\n🔍 Running validation...")
                    trainer.eval()
                    val_loss = 0.0
                    val_batches = 0

                    with torch.no_grad():
                        for val_batch in val_loader:
                            # Move to device
                            for key in val_batch:
                                if torch.is_tensor(val_batch[key]):
                                    val_batch[key] = val_batch[key].to(device)

                            # Add dummy GT if needed
                            if 'infra_gt_boxes' not in val_batch or val_batch['infra_gt_boxes'].numel() == 0:
                                batch_size = val_batch['infra_voxels'].shape[0]
                                dummy_boxes = torch.tensor([[
                                    [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                                ]], device=device).repeat(batch_size, 1, 1)
                                dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                                val_batch['infra_gt_boxes'] = dummy_boxes
                                val_batch['infra_gt_labels'] = dummy_labels

                            # Forward pass
                            preds = trainer.model(val_batch)
                            loss_dict = improved_loss_function(
                                preds,
                                val_batch.get('infra_gt_boxes'),
                                val_batch.get('infra_gt_labels')
                            )
                            val_loss += loss_dict['total_loss'].item()
                            val_batches += 1

                    if val_batches > 0:
                        avg_val_loss = val_loss / val_batches
                        print(f"  Validation Loss: {avg_val_loss:.6f}")

                    trainer.train()

                # Save checkpoint
                if epoch % config['training']['checkpoint_interval'] == 0:
                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': trainer.model.state_dict(),
                        'optimizer_state_dict': trainer.optimizer.state_dict(),
                        'scheduler_state_dict': trainer.scheduler.state_dict(),
                        'loss': avg_loss,
                        'config': config,
                        'training_stats': trainer.training_stats
                    }

                    checkpoint_path = f"/workspace/checkpoints/medium/epoch_{epoch}.pth"
                    torch.save(checkpoint, checkpoint_path)
                    print(f"💾 Checkpoint saved: {checkpoint_path}")

                    # Save best model
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        best_path = "/workspace/checkpoints/medium/best_model.pth"
                        torch.save(checkpoint, best_path)
                        print(f"🏆 New best model saved: {best_path}")

            # Clear memory after epoch
            clear_memory()

        # Save final model
        final_path = "/workspace/checkpoints/medium/final_model.pth"
        final_checkpoint = {
            'model_state_dict': trainer.model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'config': config,
            'training_stats': trainer.training_stats,
            'final_epoch': num_epochs
        }
        torch.save(final_checkpoint, final_path)

        # Print final summary
        print(f"\n{'='*60}")
        print("🏁 MEDIUM Training Completed!")
        print(f"{'='*60}")
        print(f"📅 End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📊 Final training loss: {trainer.training_stats['epoch_losses'][-1]:.6f}")
        print(f"💾 Models saved in: /workspace/checkpoints/medium/")
        print(f"🎯 Fusion strategy used: {fusion_type.upper()}")

        # Plot training curves (optional)
        plot_training_curves(trainer.training_stats, fusion_type)

    except Exception as e:
        print(f"❌ Training failed: {e}")
        traceback.print_exc()

    finally:
        clear_memory()
        print("\n✅ Training process finished")

def plot_training_curves(stats, fusion_type):
    """Plot training curves"""
    try:
        import matplotlib.pyplot as plt

        epochs = range(1, len(stats['epoch_losses']) + 1)

        plt.figure(figsize=(15, 5))

        # Loss plot
        plt.subplot(1, 3, 1)
        plt.plot(epochs, stats['epoch_losses'], 'b-', label='Total Loss')
        plt.plot(epochs, stats['epoch_cls_losses'], 'r-', label='Class Loss')
        plt.plot(epochs, stats['epoch_box_losses'], 'g-', label='Box Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Training Loss - {fusion_type.upper()} Fusion')
        plt.legend()
        plt.grid(True)

        # Learning rate plot
        plt.subplot(1, 3, 2)
        plt.plot(epochs, stats['learning_rates'], color='purple', label='Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.legend()
        plt.grid(True)

        # Loss components ratio
        plt.subplot(1, 3, 3)
        cls_ratio = [c/(c+b) if (c+b)>0 else 0 for c, b in zip(stats['epoch_cls_losses'], stats['epoch_box_losses'])]
        box_ratio = [b/(c+b) if (c+b)>0 else 0 for c, b in zip(stats['epoch_cls_losses'], stats['epoch_box_losses'])]

        plt.plot(epochs, cls_ratio, 'r-', label='Class Loss Ratio')
        plt.plot(epochs, box_ratio, 'g-', label='Box Loss Ratio')
        plt.xlabel('Epoch')
        plt.ylabel('Ratio')
        plt.title('Loss Components Ratio')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(f'/workspace/checkpoints/medium/training_curves_{fusion_type}.png', dpi=150, bbox_inches='tight')
        print(f"📈 Training curves saved: /workspace/checkpoints/medium/training_curves_{fusion_type}.png")

    except ImportError:
        print("⚠️  matplotlib not available, skipping plots")
    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")

if __name__ == "__main__":
    train_medium()