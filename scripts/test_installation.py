# /workspace/scripts/test_ultra_light.py
#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, '/workspace')

import torch
import numpy as np

def test_ultra_light_model():
    """Test if ultra-light model fits in 6GB"""

    print("🧪 Testing ULTRA-LIGHT Model Memory Usage")
    print("=" * 60)

    # Create minimal batch
    batch_size = 1
    num_voxels = 279  # From your dataset
    points_per_voxel = 8

    dummy_batch = {
        'infra_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
        'infra_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
        'infra_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),

        'vehicle_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
        'vehicle_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
        'vehicle_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),
    }

    # Test on CPU first
    print("\n1. Testing on CPU:")
    print("-" * 30)

    try:
        from src.models.ultra_light_cooperative import UltraLightCooperative

        config = {'fusion': {'type': 'average'}}
        model = UltraLightCooperative(config)
        model.eval()

        with torch.no_grad():
            preds = model(dummy_batch)

        print(f"✅ CPU test passed!")
        print(f"  Output shapes: cls={preds['cls_preds'].shape}, box={preds['box_preds'].shape}")

    except Exception as e:
        print(f"❌ CPU test failed: {e}")
        return

    # Test on GPU
    print("\n2. Testing on GPU:")
    print("-" * 30)

    if not torch.cuda.is_available():
        print("❌ CUDA not available")
        return

    try:
        # Clear GPU memory
        torch.cuda.empty_cache()

        # Move model to GPU
        model = model.cuda()

        # Move batch to GPU
        dummy_batch_gpu = {}
        for key, value in dummy_batch.items():
            dummy_batch_gpu[key] = value.cuda()

        # Test forward pass
        with torch.no_grad():
            preds_gpu = model(dummy_batch_gpu)

        print(f"✅ GPU forward pass successful!")

        # Check memory usage
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9

        print(f"  Memory allocated: {allocated:.3f} GB")
        print(f"  Memory reserved: {reserved:.3f} GB")

        if allocated < 4.0:  # Less than 4GB
            print(f"  ✅ Model fits comfortably in 6GB GPU!")
        elif allocated < 6.0:
            print(f"  ⚠️  Model uses {allocated:.3f} GB - might be tight")
        else:
            print(f"  ❌ Model uses {allocated:.3f} GB - too large!")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"❌ GPU out of memory!")

            # Try with smaller batch
            print("  Trying with HALF the voxels...")
            torch.cuda.empty_cache()

            dummy_batch_small = {}
            for key, value in dummy_batch.items():
                if 'voxels' in key:
                    dummy_batch_small[key] = value[:, :num_voxels//2, :, :].cuda()
                elif 'coords' in key or 'num_points' in key:
                    dummy_batch_small[key] = value[:, :num_voxels//2].cuda()

            try:
                with torch.no_grad():
                    preds = model(dummy_batch_small)
                print(f"  ✅ Works with {num_voxels//2} voxels")
            except:
                print(f"  ❌ Still OOM - need even smaller model")
        else:
            print(f"❌ GPU error: {e}")

    print("\n" + "="*60)
    print("✅ Memory testing completed!")

if __name__ == "__main__":
    test_ultra_light_model()