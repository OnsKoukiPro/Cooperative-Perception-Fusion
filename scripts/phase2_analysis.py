#!/usr/bin/env python3
# /workspace/scripts/phase2_analysis.py

import sys
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime
import pandas as pd
from typing import Dict, List, Tuple

sys.path.insert(0, '/workspace')

class FusionStrategyAnalyzer:
    """Analyze and compare fusion strategies in-depth"""

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ Using device: {self.device}")

        # Load your Phase 1 results
        self.results_path = "/workspace/experiments/comparison_summary.json"
        with open(self.results_path, 'r') as f:
            self.results = json.load(f)

        # Load config
        from scripts.train_medium import load_config
        self.config = load_config()

        # Load test dataset
        from src.data import DAIRV2XDataset
        from torch.utils.data import DataLoader
        from scripts.train_medium import custom_collate_fn

        print("📦 Loading datasets...")
        self.test_dataset = DAIRV2XDataset(
            root_path=self.config['dataset']['root_path'],
            split='test',
            config=self.config
        )

        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=custom_collate_fn
        )

        print(f"✅ Test dataset: {len(self.test_dataset)} samples")

    def load_model(self, fusion_type: str):
        """Load the best model for a given fusion type"""
        if fusion_type not in self.results:
            print(f"❌ No results for {fusion_type}")
            return None

        result = self.results[fusion_type]
        if 'error' in result:
            print(f"❌ Error in {fusion_type}: {result['error']}")
            return None

        # Load checkpoint
        exp_dir = result['exp_dir']
        checkpoint_path = f"{exp_dir}/checkpoints/best_model.pth"

        if not os.path.exists(checkpoint_path):
            checkpoint_path = f"{exp_dir}/checkpoints/final_model.pth"

        if not os.path.exists(checkpoint_path):
            print(f"❌ No checkpoint found for {fusion_type}")
            return None

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Create model
        from src.models.medium_cooperative import MediumCooperative
        model = MediumCooperative(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()

        return {
            'model': model,
            'checkpoint': checkpoint,
            'exp_dir': exp_dir,
            'val_loss': result['best_val_loss']
        }

    def evaluate_test_performance(self):
        """Evaluate all models on test set"""
        print("\n" + "="*60)
        print("📊 TEST SET EVALUATION")
        print("="*60)

        test_results = {}
        fusion_strategies = ['early', 'intermediate', 'late', 'attention']

        from scripts.train_medium import improved_loss_function

        for fusion_type in fusion_strategies:
            print(f"\nEvaluating {fusion_type.upper()} fusion...")

            model_info = self.load_model(fusion_type)
            if not model_info:
                continue

            model = model_info['model']
            test_loss = 0.0
            test_samples = 0

            with torch.no_grad():
                for batch in self.test_loader:
                    # Move to device
                    for key in batch:
                        if torch.is_tensor(batch[key]):
                            batch[key] = batch[key].to(self.device)

                    # Add dummy GT if needed
                    if 'infra_gt_boxes' not in batch or batch['infra_gt_boxes'].numel() == 0:
                        batch_size = batch['infra_voxels'].shape[0]
                        dummy_boxes = torch.tensor([[
                            [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                        ]], device=self.device).repeat(batch_size, 1, 1)
                        dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
                        batch['infra_gt_boxes'] = dummy_boxes
                        batch['infra_gt_labels'] = dummy_labels

                    # Forward pass
                    preds = model(batch)
                    loss_dict = improved_loss_function(
                        preds,
                        batch.get('infra_gt_boxes'),
                        batch.get('infra_gt_labels')
                    )
                    test_loss += loss_dict['total_loss'].item()
                    test_samples += 1

            avg_test_loss = test_loss / test_samples if test_samples > 0 else float('inf')

            test_results[fusion_type] = {
                'test_loss': avg_test_loss,
                'val_loss': model_info['val_loss'],
                'generalization_gap': avg_test_loss - model_info['val_loss'],
                'generalization_pct': ((avg_test_loss - model_info['val_loss']) / model_info['val_loss']) * 100
            }

            print(f"  Test Loss: {avg_test_loss:.6f}")
            print(f"  Val Loss:  {model_info['val_loss']:.6f}")
            print(f"  Gap:       {avg_test_loss - model_info['val_loss']:.6f} (+{((avg_test_loss - model_info['val_loss'])/model_info['val_loss'])*100:.1f}%)")

        # Create comparison table
        print("\n" + "="*60)
        print("📋 TEST PERFORMANCE COMPARISON")
        print("="*60)
        print(f"{'Strategy':<15} {'Val Loss':<12} {'Test Loss':<12} {'Gap':<12} {'Overfit':<10}")
        print("-"*60)

        for fusion_type in fusion_strategies:
            if fusion_type in test_results:
                result = test_results[fusion_type]
                val_loss = result['val_loss']
                test_loss = result['test_loss']
                gap = result['generalization_gap']
                gap_pct = result['generalization_pct']

                if gap_pct > 10:
                    status = "⚠️ High"
                elif gap_pct > 5:
                    status = "⚠️ Medium"
                else:
                    status = "✅ Low"

                print(f"{fusion_type:<15} {val_loss:<12.6f} {test_loss:<12.6f} {gap:<12.6f} {status:<10}")

        return test_results

    def analyze_robustness(self):
        """Test models under different constraints"""
        print("\n" + "="*60)
        print("🛡️  ROBUSTNESS ANALYSIS")
        print("="*60)

        from scripts.train_medium import improved_loss_function

        fusion_strategies = ['early', 'intermediate', 'late', 'attention']
        robustness_results = {}

        # Test scenarios
        scenarios = {
            'baseline': lambda x: x,  # No modification
            'occlusion_30': self._apply_occlusion,  # 30% occlusion
            'noise_std01': self._apply_noise,  # Add noise
            'sensor_failure': self._simulate_sensor_failure,  # One sensor fails
        }

        for scenario_name, scenario_func in scenarios.items():
            print(f"\n🔍 Scenario: {scenario_name}")
            print("-"*40)

            scenario_results = {}

            for fusion_type in fusion_strategies:
                model_info = self.load_model(fusion_type)
                if not model_info:
                    continue

                model = model_info['model']
                scenario_loss = 0.0
                scenario_samples = 0

                with torch.no_grad():
                    for batch in self.test_loader:
                        # Apply scenario modification
                        modified_batch = scenario_func(batch)

                        # Move to device
                        for key in modified_batch:
                            if torch.is_tensor(modified_batch[key]):
                                modified_batch[key] = modified_batch[key].to(self.device)

                        # Add dummy GT
                        if 'infra_gt_boxes' not in modified_batch or modified_batch['infra_gt_boxes'].numel() == 0:
                            batch_size = modified_batch['infra_voxels'].shape[0]
                            dummy_boxes = torch.tensor([[
                                [25.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                            ]], device=self.device).repeat(batch_size, 1, 1)
                            dummy_labels = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
                            modified_batch['infra_gt_boxes'] = dummy_boxes
                            modified_batch['infra_gt_labels'] = dummy_labels

                        # Forward pass
                        preds = model(modified_batch)
                        loss_dict = improved_loss_function(
                            preds,
                            modified_batch.get('infra_gt_boxes'),
                            modified_batch.get('infra_gt_labels')
                        )
                        scenario_loss += loss_dict['total_loss'].item()
                        scenario_samples += 1

                avg_loss = scenario_loss / scenario_samples if scenario_samples > 0 else float('inf')
                scenario_results[fusion_type] = avg_loss

                print(f"  {fusion_type}: {avg_loss:.6f}")

            robustness_results[scenario_name] = scenario_results

        # Create robustness comparison
        self._plot_robustness_results(robustness_results)
        return robustness_results

    def _apply_occlusion(self, batch, occlusion_rate=0.3):
        """Simulate occlusion by removing points"""
        modified_batch = batch.copy()

        # Randomly occlude vehicle points
        if 'vehicle_voxels' in batch:
            voxels = batch['vehicle_voxels'].clone()
            mask = torch.rand_like(voxels[..., 0]) > occlusion_rate
            voxels[~mask] = 0
            modified_batch['vehicle_voxels'] = voxels

        return modified_batch

    def _apply_noise(self, batch, noise_std=0.1):
        """Add Gaussian noise to point coordinates"""
        modified_batch = batch.copy()

        # Add noise to both sensors
        for sensor in ['infra', 'vehicle']:
            voxel_key = f'{sensor}_voxels'
            if voxel_key in batch:
                voxels = batch[voxel_key].clone()
                # Add noise to xyz coordinates (first 3 channels)
                noise = torch.randn_like(voxels[..., :3]) * noise_std
                voxels[..., :3] += noise
                modified_batch[voxel_key] = voxels

        return modified_batch

    def _simulate_sensor_failure(self, batch):
        """Simulate infrastructure sensor failure"""
        modified_batch = batch.copy()

        # Zero out infrastructure voxels
        if 'infra_voxels' in batch:
            modified_batch['infra_voxels'] = torch.zeros_like(batch['infra_voxels'])

        return modified_batch

    def _plot_robustness_results(self, robustness_results):
        """Plot robustness comparison"""
        try:
            fusion_strategies = ['early', 'intermediate', 'late', 'attention']
            scenarios = list(robustness_results.keys())

            # Prepare data
            data = {}
            for fusion in fusion_strategies:
                data[fusion] = []
                for scenario in scenarios:
                    if fusion in robustness_results[scenario]:
                        data[fusion].append(robustness_results[scenario][fusion])
                    else:
                        data[fusion].append(0)

            # Create plot
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            # Bar chart
            x = np.arange(len(scenarios))
            width = 0.2
            colors = {'early': 'blue', 'intermediate': 'green', 'late': 'red', 'attention': 'purple'}

            for i, (fusion, values) in enumerate(data.items()):
                axes[0].bar(x + i*width - width*1.5, values, width,
                           label=fusion.upper(), color=colors.get(fusion, 'gray'))

            axes[0].set_xlabel('Scenario')
            axes[0].set_ylabel('Loss')
            axes[0].set_title('Robustness Analysis - Loss by Scenario')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([s.replace('_', '\n') for s in scenarios])
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Performance degradation chart
            if 'baseline' in robustness_results:
                baseline = robustness_results['baseline']
                degradation = {}

                for scenario in scenarios:
                    if scenario == 'baseline':
                        continue

                    degradation[scenario] = {}
                    for fusion in fusion_strategies:
                        if fusion in robustness_results[scenario] and fusion in baseline:
                            base = baseline[fusion]
                            current = robustness_results[scenario][fusion]
                            degradation[scenario][fusion] = ((current - base) / base) * 100

                # Plot degradation
                scenario_keys = list(degradation.keys())
                x_degrade = np.arange(len(scenario_keys))

                for i, fusion in enumerate(fusion_strategies):
                    values = [degradation[scenario].get(fusion, 0) for scenario in scenario_keys]
                    axes[1].plot(x_degrade, values, 'o-', label=fusion.upper(),
                                color=colors.get(fusion, 'gray'), linewidth=2)

                axes[1].set_xlabel('Scenario')
                axes[1].set_ylabel('Performance Degradation (%)')
                axes[1].set_title('Performance Degradation under Constraints')
                axes[1].set_xticks(x_degrade)
                axes[1].set_xticklabels([s.replace('_', '\n') for s in scenario_keys])
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
                axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)

            plt.tight_layout()
            robustness_plot = "/workspace/experiments/robustness_analysis.png"
            plt.savefig(robustness_plot, dpi=150, bbox_inches='tight')
            print(f"\n📈 Robustness plot saved: {robustness_plot}")
            plt.close()

        except Exception as e:
            print(f"⚠️  Could not create robustness plot: {e}")

    def analyze_computational_efficiency(self):
        """Analyze computational efficiency of each model"""
        print("\n" + "="*60)
        print("⚡ COMPUTATIONAL EFFICIENCY ANALYSIS")
        print("="*60)

        fusion_strategies = ['early', 'intermediate', 'late', 'attention']
        efficiency_results = {}

        # Create dummy input for profiling
        batch_size = 1
        num_voxels = 1000
        points_per_voxel = 8

        dummy_batch = {
            'infra_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
            'infra_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
            'infra_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),
            'vehicle_voxels': torch.randn(batch_size, num_voxels, points_per_voxel, 4),
            'vehicle_coords': torch.randint(0, 100, (batch_size, num_voxels, 3)),
            'vehicle_num_points': torch.randint(1, points_per_voxel+1, (batch_size, num_voxels)),
        }

        for fusion_type in fusion_strategies:
            print(f"\n📊 Profiling {fusion_type.upper()} fusion...")

            model_info = self.load_model(fusion_type)
            if not model_info:
                continue

            model = model_info['model']

            # Move dummy batch to device
            dummy_batch_device = {}
            for key, value in dummy_batch.items():
                dummy_batch_device[key] = value.to(self.device)

            # Warm-up
            for _ in range(5):
                with torch.no_grad():
                    _ = model(dummy_batch_device)

            # Measure inference time
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()

            n_iterations = 50
            for _ in range(n_iterations):
                with torch.no_grad():
                    _ = model(dummy_batch_device)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.time()

            avg_inference_time = (end_time - start_time) / n_iterations * 1000  # ms

            # Measure memory usage
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    _ = model(dummy_batch_device)
                peak_memory = torch.cuda.max_memory_allocated() / 1e9  # GB

            # Count parameters (already in results)
            params = model_info['checkpoint'].get('total_params',
                                                 sum(p.numel() for p in model.parameters()))

            efficiency_results[fusion_type] = {
                'inference_time_ms': avg_inference_time,
                'peak_memory_gb': peak_memory if torch.cuda.is_available() else None,
                'parameters': params,
                'fps': 1000 / avg_inference_time  # Frames per second
            }

            print(f"  Inference Time: {avg_inference_time:.2f} ms")
            print(f"  FPS: {1000/avg_inference_time:.1f}")
            if torch.cuda.is_available():
                print(f"  Peak Memory: {peak_memory:.3f} GB")
            print(f"  Parameters: {params:,}")

        # Create efficiency comparison
        self._plot_efficiency_results(efficiency_results)
        return efficiency_results

    def _plot_efficiency_results(self, efficiency_results):
        """Plot computational efficiency comparison"""
        try:
            fusion_strategies = list(efficiency_results.keys())

            # Prepare data
            inference_times = [efficiency_results[f]['inference_time_ms'] for f in fusion_strategies]
            fps_values = [efficiency_results[f]['fps'] for f in fusion_strategies]
            memory_values = [efficiency_results[f]['peak_memory_gb']
                           for f in fusion_strategies if efficiency_results[f]['peak_memory_gb']]

            # Create plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            colors = ['blue', 'green', 'red', 'purple']

            # Inference time
            bars1 = axes[0].bar(fusion_strategies, inference_times, color=colors[:len(fusion_strategies)])
            axes[0].set_xlabel('Fusion Strategy')
            axes[0].set_ylabel('Inference Time (ms)')
            axes[0].set_title('Inference Time Comparison')
            axes[0].grid(True, alpha=0.3, axis='y')
            for bar, time_val in zip(bars1, inference_times):
                axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'{time_val:.1f}', ha='center', va='bottom')

            # FPS
            bars2 = axes[1].bar(fusion_strategies, fps_values, color=colors[:len(fusion_strategies)])
            axes[1].set_xlabel('Fusion Strategy')
            axes[1].set_ylabel('Frames per Second (FPS)')
            axes[1].set_title('Throughput Comparison')
            axes[1].grid(True, alpha=0.3, axis='y')
            for bar, fps_val in zip(bars2, fps_values):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'{fps_val:.1f}', ha='center', va='bottom')

            # Memory usage
            if memory_values:
                bars3 = axes[2].bar(fusion_strategies[:len(memory_values)], memory_values,
                                   color=colors[:len(memory_values)])
                axes[2].set_xlabel('Fusion Strategy')
                axes[2].set_ylabel('Peak Memory (GB)')
                axes[2].set_title('Memory Usage Comparison')
                axes[2].grid(True, alpha=0.3, axis='y')
                for bar, mem_val in zip(bars3, memory_values):
                    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                               f'{mem_val:.3f}', ha='center', va='bottom')

            plt.tight_layout()
            efficiency_plot = "/workspace/experiments/efficiency_analysis.png"
            plt.savefig(efficiency_plot, dpi=150, bbox_inches='tight')
            print(f"\n📈 Efficiency plot saved: {efficiency_plot}")
            plt.close()

        except Exception as e:
            print(f"⚠️  Could not create efficiency plot: {e}")

    def generate_comprehensive_report(self, test_results, robustness_results, efficiency_results):
        """Generate comprehensive analysis report"""
        print("\n" + "="*60)
        print("📋 COMPREHENSIVE ANALYSIS REPORT")
        print("="*60)

        report = {
            'analysis_date': datetime.now().isoformat(),
            'device': str(self.device),
            'test_dataset_size': len(self.test_dataset),
            'test_results': test_results,
            'robustness_results': robustness_results,
            'efficiency_results': efficiency_results,
            'phase1_summary': self.results
        }

        # Save report
        report_path = "/workspace/experiments/phase2_analysis_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"\n💾 Report saved: {report_path}")

        # Print summary
        print("\n" + "="*60)
        print("🎯 KEY FINDINGS")
        print("="*60)

        # Best performing strategy
        if test_results:
            best_strategy = min(test_results.items(), key=lambda x: x[1]['test_loss'])
            print(f"\n🏆 BEST OVERALL STRATEGY: {best_strategy[0].upper()}")
            print(f"   Test Loss: {best_strategy[1]['test_loss']:.6f}")
            print(f"   Val Loss:  {best_strategy[1]['val_loss']:.6f}")

        # Most robust strategy
        if robustness_results and 'baseline' in robustness_results:
            baseline = robustness_results['baseline']
            degradation_by_strategy = {}

            for scenario, results in robustness_results.items():
                if scenario == 'baseline':
                    continue

                for fusion, loss in results.items():
                    if fusion in baseline:
                        degradation = ((loss - baseline[fusion]) / baseline[fusion]) * 100
                        if fusion not in degradation_by_strategy:
                            degradation_by_strategy[fusion] = []
                        degradation_by_strategy[fusion].append(degradation)

            # Average degradation across all scenarios
            avg_degradation = {}
            for fusion, degradations in degradation_by_strategy.items():
                avg_degradation[fusion] = np.mean(degradations)

            if avg_degradation:
                most_robust = min(avg_degradation.items(), key=lambda x: x[1])
                print(f"\n🛡️  MOST ROBUST STRATEGY: {most_robust[0].upper()}")
                print(f"   Average degradation: {most_robust[1]:.1f}%")

        # Most efficient strategy
        if efficiency_results:
            fastest = min(efficiency_results.items(), key=lambda x: x[1]['inference_time_ms'])
            print(f"\n⚡ MOST EFFICIENT STRATEGY: {fastest[0].upper()}")
            print(f"   Inference Time: {fastest[1]['inference_time_ms']:.1f} ms")
            print(f"   FPS: {fastest[1]['fps']:.1f}")

        print("\n" + "="*60)
        print("✅ PHASE 2 - IN-DEPTH ANALYSIS COMPLETED!")
        print("="*60)

def main():
    """Main analysis function"""
    print("="*80)
    print("🎯 PHASE 2: IN-DEPTH FUSION STRATEGY ANALYSIS")
    print("="*80)

    analyzer = FusionStrategyAnalyzer()

    # 1. Test set evaluation
    test_results = analyzer.evaluate_test_performance()

    # 2. Robustness analysis
    robustness_results = analyzer.analyze_robustness()

    # 3. Computational efficiency analysis
    efficiency_results = analyzer.analyze_computational_efficiency()

    # 4. Generate comprehensive report
    analyzer.generate_comprehensive_report(test_results, robustness_results, efficiency_results)

    print("\n📁 All results saved in: /workspace/experiments/")
    print("📊 Key files generated:")
    print("   - phase2_analysis_report.json")
    print("   - robustness_analysis.png")
    print("   - efficiency_analysis.png")

if __name__ == "__main__":
    main()