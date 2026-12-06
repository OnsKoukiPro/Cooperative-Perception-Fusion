# /workspace/scripts/compare_fusion_strategies.py
#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, '/workspace')

import torch
import numpy as np

def compare_fusion_strategies():
    """Compare different fusion strategies"""

    print("🔬 Comparing Fusion Strategies")
    print("=" * 60)

    # Test configurations
    fusion_strategies = ['early', 'intermediate', 'late', 'attention']

    results = {}

    for fusion_type in fusion_strategies:
        print(f"\nTesting {fusion_type.upper()} fusion:")
        print("-" * 40)

        try:
            # Create config
            config = {
                'dataset': {
                    'root_path': '/workspace/data/dair_v2x',
                },
                'model': {
                    'name': 'MediumCooperative',
                    'feature_dim': 128,
                    'fusion': {
                        'type': fusion_type,
                        'feature_dim': 128,
                    },
                    'head': {
                        'num_classes': 1,
                        'box_dim': 7
                    }
                },
                'training': {
                    'batch_size': 1,
                    'num_epochs': 3,  # Quick test
                    'learning_rate': 0.0005,
                }
            }

            # Import and create model
            from src.models.medium_cooperative import MediumCooperative
            model = MediumCooperative(config)

            # Test on CPU first
            device = torch.device('cpu')
            model = model.to(device)

            # Create dummy batch
            batch_size = 1
            num_voxels = 279
            points_per_voxel = 8

            dummy_batch = {
                'infra_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
                'infra_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
                'infra_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),

                'vehicle_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
                'vehicle_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
                'vehicle_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),
            }

            # Forward pass
            model.eval()
            with torch.no_grad():
                preds = model(dummy_batch)

            print(f"  ✅ {fusion_type} fusion works!")
            print(f"    Output shapes: cls={preds['cls_preds'].shape}, box={preds['box_preds'].shape}")

            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            print(f"    Parameters: {total_params:,}")

            # Memory test on GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                model = model.cuda()

                dummy_batch_gpu = {}
                for key, value in dummy_batch.items():
                    dummy_batch_gpu[key] = value.cuda()

                with torch.no_grad():
                    preds_gpu = model(dummy_batch_gpu)

                allocated = torch.cuda.memory_allocated() / 1e9
                print(f"    GPU memory: {allocated:.3f} GB")

                results[fusion_type] = {
                    'parameters': total_params,
                    'gpu_memory_gb': allocated,
                    'works': True
                }
            else:
                results[fusion_type] = {
                    'parameters': total_params,
                    'works': True
                }

        except Exception as e:
            print(f"  ❌ {fusion_type} fusion failed: {e}")
            results[fusion_type] = {'works': False, 'error': str(e)}

    # Print comparison
    print(f"\n{'='*60}")
    print("📊 FUSION STRATEGIES COMPARISON")
    print("=" * 60)
    print(f"{'Fusion Type':<15} {'Works':<10} {'Parameters':<15} {'GPU Memory (GB)':<15}")
    print("-" * 60)

    for fusion_type in fusion_strategies:
        result = results[fusion_type]
        if result.get('works'):
            params = f"{result.get('parameters', 0):,}"
            memory = f"{result.get('gpu_memory_gb', 0):.3f}" if 'gpu_memory_gb' in result else "N/A"
            print(f"{fusion_type:<15} {'✅':<10} {params:<15} {memory:<15}")
        else:
            print(f"{fusion_type:<15} {'❌':<10} {'-':<15} {'-':<15}")

    print("\n💡 RECOMMENDATION:")
    print("  - For your 6.44 GB GPU, all strategies should work")
    print("  - Intermediate fusion is often a good balance")
    print("  - Early fusion is simplest but may lose modality-specific features")
    print("  - Attention fusion is most sophisticated but uses more memory")

    return results

if __name__ == "__main__":
    compare_fusion_strategies()