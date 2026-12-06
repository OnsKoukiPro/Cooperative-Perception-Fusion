#!/usr/bin/env python3
# /workspace/scripts/evaluate_fusions.py

import sys
import os
import json
import torch
import numpy as np
from datetime import datetime

sys.path.insert(0, '/workspace')

def load_best_model(fusion_type, experiments_dir="/workspace/experiments"):
    """Load the best model for a given fusion type"""
    # Find the latest experiment for this fusion type
    exp_dirs = []
    for d in os.listdir(experiments_dir):
        if d.startswith(fusion_type + "_"):
            exp_dirs.append(d)

    if not exp_dirs:
        print(f"❌ No experiments found for {fusion_type} fusion")
        return None

    # Get the most recent experiment
    latest_exp = sorted(exp_dirs)[-1]
    exp_path = os.path.join(experiments_dir, latest_exp)

    # Find the best model checkpoint
    checkpoint_path = os.path.join(exp_path, "checkpoints", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(exp_path, "checkpoints", "final_model.pth")

    if not os.path.exists(checkpoint_path):
        print(f"❌ No checkpoint found for {fusion_type} fusion in {exp_path}")
        return None

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint['config']

    # Create model
    from src.models.medium_cooperative import MediumCooperative
    model = MediumCooperative(config)
    model.load_state_dict(checkpoint['model_state_dict'])

    return {
        'model': model,
        'config': config,
        'checkpoint': checkpoint,
        'exp_path': exp_path,
        'val_loss': checkpoint.get('loss', float('inf'))
    }

def evaluate_model_on_test(model_info, test_loader, device):
    """Evaluate a model on the test set"""
    model = model_info['model'].to(device)
    model.eval()

    from scripts.train_medium import improved_loss_function, custom_collate_fn

    test_losses = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # Move batch to device
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(device)

            # Add dummy GT if needed
            if 'infra_gt_boxes' not in batch or batch['infra_gt_boxes'].numel() == 0:
                batch_size = batch['infra_voxels'].shape[0]
                dummy_boxes = torch.tensor([[
                    [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                ]], device=device).repeat(batch_size, 1, 1)
                dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                batch['infra_gt_boxes'] = dummy_boxes
                batch['infra_gt_labels'] = dummy_labels

            # Forward pass
            preds = model(batch)
            loss_dict = improved_loss_function(
                preds,
                batch.get('infra_gt_boxes'),
                batch.get('infra_gt_labels')
            )
            test_losses.append(loss_dict['total_loss'].item())

            # Print progress
            if (batch_idx + 1) % 5 == 0:
                print(f"  Processed {batch_idx + 1}/{len(test_loader)} batches")

    avg_test_loss = np.mean(test_losses) if test_losses else float('inf')
    return avg_test_loss

def analyze_predictions(model_info, test_sample, device):
    """Analyze predictions for a single test sample"""
    model = model_info['model'].to(device)
    model.eval()

    with torch.no_grad():
        # Prepare batch
        batch = {}
        for key, value in test_sample.items():
            if torch.is_tensor(value):
                batch[key] = value.unsqueeze(0).to(device)
            else:
                batch[key] = [value]

        # Add dummy GT if needed
        if 'infra_gt_boxes' not in batch or batch['infra_gt_boxes'].numel() == 0:
            dummy_boxes = torch.tensor([[
                [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
            ]], device=device).unsqueeze(0)
            dummy_labels = torch.zeros(1, 1, dtype=torch.long, device=device)
            batch['infra_gt_boxes'] = dummy_boxes
            batch['infra_gt_labels'] = dummy_labels

        # Get predictions
        preds = model(batch)

        # Analyze prediction statistics
        cls_preds = preds['cls_preds']
        box_preds = preds['box_preds']

        stats = {
            'cls_mean': cls_preds.mean().item(),
            'cls_std': cls_preds.std().item(),
            'cls_min': cls_preds.min().item(),
            'cls_max': cls_preds.max().item(),
            'box_mean': box_preds.mean().item(),
            'box_std': box_preds.std().item(),
            'output_shape': {
                'cls': list(cls_preds.shape),
                'box': list(box_preds.shape)
            }
        }

        return stats

def main():
    """Main evaluation function"""
    print("=" * 80)
    print("🔬 FUSION STRATEGY EVALUATION - TEST SET ANALYSIS")
    print("=" * 80)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ Using device: {device}")

    # Load test dataset
    from src.data import DAIRV2XDataset
    from torch.utils.data import DataLoader
    from scripts.train_medium import custom_collate_fn, load_config

    config = load_config()

    print("📦 Loading test dataset...")
    test_dataset = DAIRV2XDataset(
        root_path=config['dataset']['root_path'],
        split='test',
        config=config
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=custom_collate_fn
    )

    print(f"✅ Test samples: {len(test_dataset)}")

    # Fusion strategies to evaluate
    fusion_strategies = ['early', 'intermediate', 'late', 'attention']

    results = {}

    # Evaluate each fusion strategy
    for fusion_type in fusion_strategies:
        print(f"\n{'='*60}")
        print(f"Evaluating {fusion_type.upper()} fusion...")
        print(f"{'='*60}")

        try:
            # Load best model
            model_info = load_best_model(fusion_type)
            if not model_info:
                print(f"❌ Could not load model for {fusion_type}")
                results[fusion_type] = {'error': 'Model not found'}
                continue

            print(f"✅ Loaded model from: {model_info['exp_path']}")
            print(f"   Validation loss during training: {model_info['val_loss']:.6f}")

            # Evaluate on test set
            print(f"   Evaluating on test set ({len(test_dataset)} samples)...")
            test_loss = evaluate_model_on_test(model_info, test_loader, device)

            # Analyze predictions on a sample
            if len(test_dataset) > 0:
                sample = test_dataset[0]
                pred_stats = analyze_predictions(model_info, sample, device)
            else:
                pred_stats = {}

            results[fusion_type] = {
                'test_loss': float(test_loss),
                'val_loss': float(model_info['val_loss']),
                'prediction_stats': pred_stats,
                'model_path': model_info['exp_path']
            }

            print(f"✅ Test loss: {test_loss:.6f}")

        except Exception as e:
            print(f"❌ Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            results[fusion_type] = {'error': str(e)}

    # Print comparison table
    print(f"\n{'='*80}")
    print("📊 EVALUATION RESULTS SUMMARY")
    print("=" * 80)

    print(f"\n{'Fusion Strategy':<20} {'Val Loss':<12} {'Test Loss':<12} {'Diff (%)':<10} {'Status':<10}")
    print("-" * 80)

    for fusion_type in fusion_strategies:
        result = results.get(fusion_type, {})

        if 'error' in result:
            print(f"{fusion_type:<20} {'N/A':<12} {'N/A':<12} {'N/A':<10} {'❌ Failed':<10}")
        else:
            val_loss = result['val_loss']
            test_loss = result['test_loss']

            # Calculate difference (overfitting indicator)
            if val_loss > 0:
                diff_pct = ((test_loss - val_loss) / val_loss) * 100
            else:
                diff_pct = float('inf')

            status = "✅ Good" if abs(diff_pct) < 20 else "⚠️ Overfit" if diff_pct > 20 else "⚠️ Underfit"

            print(f"{fusion_type:<20} {val_loss:<12.6f} {test_loss:<12.6f} {diff_pct:<10.1f} {status:<10}")

    # Create detailed report
    report = {
        'evaluation_date': datetime.now().isoformat(),
        'device': str(device),
        'test_dataset_size': len(test_dataset),
        'results': results
    }

    # Save report
    report_path = "/workspace/experiments/evaluation_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n💾 Detailed report saved: {report_path}")

    # Generate recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print("-" * 60)

    successful_results = {k: v for k, v in results.items() if 'error' not in v}

    if successful_results:
        # Find best performing strategy
        best_strategy = min(successful_results.items(),
                          key=lambda x: x[1]['test_loss'])

        print(f"🏆 Best performing strategy: {best_strategy[0].upper()}")
        print(f"   Test Loss: {best_strategy[1]['test_loss']:.6f}")
        print(f"   Validation Loss: {best_strategy[1]['val_loss']:.6f}")

        # Check for overfitting
        print(f"\n🔍 Overfitting Analysis:")
        for fusion_type, result in successful_results.items():
            val_loss = result['val_loss']
            test_loss = result['test_loss']
            diff_pct = ((test_loss - val_loss) / val_loss) * 100 if val_loss > 0 else float('inf')

            if abs(diff_pct) > 20:
                print(f"   ⚠️  {fusion_type}: Significant difference ({diff_pct:.1f}%)")
            else:
                print(f"   ✅ {fusion_type}: Good generalization")

    print(f"\n✅ Evaluation completed!")
    print("=" * 80)

if __name__ == "__main__":
    main()