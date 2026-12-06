#!/usr/bin/env python3
# /workspace/scripts/train_all_fusions.py

import sys
import os
import json
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, '/workspace')

def train_fusion_strategy(fusion_type, config_overrides=None):
    """Train a single fusion strategy with consistent settings"""
    print(f"\n{'='*60}")
    print(f"🚀 Training {fusion_type.upper()} Fusion Strategy")
    print(f"{'='*60}")

    # Load base config
    from scripts.train_medium import load_config, setup_memory_optimization
    config = load_config()

    # Override fusion type
    config['model']['fusion']['type'] = fusion_type

    # Apply any additional overrides - only update, don't replace entire sections
    if config_overrides:
        for key, value in config_overrides.items():
            if key in config and isinstance(config[key], dict) and isinstance(value, dict):
                # Merge dictionaries for nested structures
                config[key].update(value)
            else:
                config[key] = value

    # Create unique experiment directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = f"/workspace/experiments/{fusion_type}_{timestamp}"
    checkpoint_dir = f"{exp_dir}/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(f"{exp_dir}/logs", exist_ok=True)

    # Set checkpoint path in config
    config['experiment'] = {
        'dir': exp_dir,
        'checkpoint_dir': checkpoint_dir,
        'fusion_type': fusion_type,
        'timestamp': timestamp
    }

    # Import and run training with modified paths
    from scripts.train_medium import train_medium, MediumCooperativeTrainer, custom_collate_fn
    from scripts.train_medium import clear_memory, improved_loss_function, plot_training_curves

    # We need to modify train_medium to use our custom directories
    # Instead of modifying the original, we'll run a custom training loop

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Import dataset
    from src.data import DAIRV2XDataset
    from torch.utils.data import DataLoader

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

    test_dataset = DAIRV2XDataset(
        root_path=config['dataset']['root_path'],
        split='test',
        config=config
    )

    print(f"✅ Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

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

    test_loader = DataLoader(
        test_dataset,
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

    # Track best model
    best_val_loss = float('inf')
    best_epoch = 0

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 40)

        # Training phase
        trainer.train()
        epoch_loss = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(train_loader):
            # Clear memory occasionally
            if batch_idx % 5 == 0:
                clear_memory()

            # Move batch to device
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(device, non_blocking=True)

            # Add dummy ground truth if needed (same as original)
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
                batch_count += 1

                # Print progress
                if batch_idx % 4 == 0:
                    current_lr = trainer.optimizer.param_groups[0]['lr']
                    print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.6f}")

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

            # Update learning rate
            trainer.scheduler.step()
            current_lr = trainer.optimizer.param_groups[0]['lr']

            # Store statistics
            trainer.training_stats['epoch_losses'].append(avg_loss)
            trainer.training_stats['learning_rates'].append(current_lr)

            print(f"\n📊 Epoch {epoch} Summary:")
            print(f"  Average Loss: {avg_loss:.6f}")
            print(f"  Learning Rate: {current_lr:.6f}")

            # Validation
            if len(val_loader) > 0:
                print(f"🔍 Running validation...")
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

                    # Save best model
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        best_epoch = epoch

                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': trainer.model.state_dict(),
                            'optimizer_state_dict': trainer.optimizer.state_dict(),
                            'scheduler_state_dict': trainer.scheduler.state_dict(),
                            'loss': avg_val_loss,
                            'config': config,
                            'training_stats': trainer.training_stats
                        }

                        checkpoint_path = f"{checkpoint_dir}/best_model.pth"
                        torch.save(checkpoint, checkpoint_path)
                        print(f"🏆 New best model saved: {checkpoint_path}")

                trainer.train()

            # Save checkpoint periodically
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

                checkpoint_path = f"{checkpoint_dir}/epoch_{epoch}.pth"
                torch.save(checkpoint, checkpoint_path)

        # Clear memory after epoch
        clear_memory()

    # Save final model
    final_checkpoint = {
        'model_state_dict': trainer.model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'config': config,
        'training_stats': trainer.training_stats,
        'final_epoch': num_epochs,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch
    }
    final_path = f"{checkpoint_dir}/final_model.pth"
    torch.save(final_checkpoint, final_path)

    # Save training stats
    stats_path = f"{exp_dir}/training_stats.json"
    with open(stats_path, 'w') as f:
        # Convert tensors to lists for JSON serialization
        json_stats = {
            'epoch_losses': [float(x) for x in trainer.training_stats['epoch_losses']],
            'learning_rates': [float(x) for x in trainer.training_stats['learning_rates']],
            'best_val_loss': float(best_val_loss),
            'best_epoch': best_epoch,
            'total_params': total_params,
            'trainable_params': trainable_params
        }
        json.dump(json_stats, f, indent=2)

    # Plot training curves
    try:
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        epochs = range(1, len(trainer.training_stats['epoch_losses']) + 1)
        plt.plot(epochs, trainer.training_stats['epoch_losses'], 'b-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{fusion_type.upper()} Fusion - Training Loss')
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(epochs, trainer.training_stats['learning_rates'], 'r-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title(f'{fusion_type.upper()} Fusion - Learning Rate')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = f"{exp_dir}/training_curves.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📈 Training curves saved: {plot_path}")
        plt.close()
    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")

    print(f"\n✅ {fusion_type.upper()} Fusion Training Completed!")
    print(f"📊 Best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
    print(f"💾 Experiment saved in: {exp_dir}")

    return {
        'fusion_type': fusion_type,
        'exp_dir': exp_dir,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'final_loss': trainer.training_stats['epoch_losses'][-1] if trainer.training_stats['epoch_losses'] else None,
        'total_params': total_params
    }

def main():
    """Main function to train all fusion strategies"""
    print("=" * 80)
    print("🎯 COMPREHENSIVE FUSION STRATEGY COMPARISON - PHASE 1")
    print("=" * 80)

    # Create experiments directory
    os.makedirs("/workspace/experiments", exist_ok=True)

    # Define fusion strategies to test
    fusion_strategies = ['early', 'intermediate', 'late', 'attention']

    # Common configuration for all strategies
    common_config = {
        'training': {
            'num_epochs': 10,  # Same as your successful run
        }
    }

    results = {}

    # Train each fusion strategy
    for fusion_type in fusion_strategies:
        print(f"\n{'='*60}")
        print(f"🚀 STARTING: {fusion_type.upper()} FUSION")
        print(f"{'='*60}")

        try:
            result = train_fusion_strategy(fusion_type, common_config)
            results[fusion_type] = result
            print(f"✅ Successfully trained {fusion_type} fusion")
        except Exception as e:
            print(f"❌ Failed to train {fusion_type} fusion: {e}")
            import traceback
            traceback.print_exc()
            results[fusion_type] = {'error': str(e)}

    # Generate comprehensive comparison report
    print(f"\n{'='*80}")
    print("📊 FINAL COMPARISON RESULTS")
    print("=" * 80)

    # Create comparison table
    print(f"\n{'Fusion Strategy':<20} {'Best Val Loss':<15} {'Best Epoch':<12} {'Params':<15} {'Status':<10}")
    print("-" * 80)

    for fusion_type in fusion_strategies:
        result = results.get(fusion_type, {})

        if 'error' in result:
            print(f"{fusion_type:<20} {'N/A':<15} {'N/A':<12} {'N/A':<15} {'❌ Failed':<10}")
        else:
            best_loss = result.get('best_val_loss', float('inf'))
            best_epoch = result.get('best_epoch', 0)
            params = result.get('total_params', 0)

            print(f"{fusion_type:<20} {best_loss:<15.6f} {best_epoch:<12} {params:,}<15 {'✅ Success':<10}")

    # Create comparison plot
    try:
        plt.figure(figsize=(12, 6))

        colors = {'early': 'blue', 'intermediate': 'green', 'late': 'red', 'attention': 'purple'}

        for fusion_type in fusion_strategies:
            result = results.get(fusion_type, {})
            if 'error' not in result:
                # Load training stats
                stats_path = f"{result['exp_dir']}/training_stats.json"
                try:
                    with open(stats_path, 'r') as f:
                        stats = json.load(f)

                    epochs = range(1, len(stats['epoch_losses']) + 1)
                    plt.plot(epochs, stats['epoch_losses'],
                            color=colors.get(fusion_type, 'gray'),
                            linewidth=2,
                            label=f'{fusion_type.upper()} Fusion')
                except Exception as e:
                    print(f"⚠️  Could not load stats for {fusion_type}: {e}")

        plt.xlabel('Epoch')
        plt.ylabel('Training Loss')
        plt.title('Fusion Strategy Comparison - Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        comparison_path = "/workspace/experiments/fusion_comparison.png"
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        print(f"\n📈 Comparison plot saved: {comparison_path}")
        plt.close()
    except Exception as e:
        print(f"⚠️  Could not create comparison plot: {e}")

    # Save results summary
    summary_path = "/workspace/experiments/comparison_summary.json"
    with open(summary_path, 'w') as f:
        # Convert to serializable format
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                serializable_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, (int, float, str, bool, type(None))):
                        serializable_results[key][k] = v
                    else:
                        serializable_results[key][k] = str(v)

        json.dump(serializable_results, f, indent=2)

    print(f"\n💾 Results summary saved: {summary_path}")
    print(f"\n✅ Phase 1 - Comparative Baseline - COMPLETED!")
    print("=" * 80)

if __name__ == "__main__":
    main()