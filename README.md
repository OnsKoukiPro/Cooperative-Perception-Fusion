<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg?v=2"><img src=".github/assets/banner-light.svg?v=2" alt="Beyond one sensor. Fusion strategies for automotive V2X." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/stats-dark.svg?v=2"><img src=".github/assets/stats-light.svg?v=2" alt="Two LiDAR sources, four fusion variants, a 3D detection pipeline, ten epochs in archived runs." width="100%"></picture>

**Stratégies de Fusion pour la Perception Coopérative Automotive**

A research prototype exploring how a vehicle and roadside infrastructure can combine LiDAR observations for 3D object detection. The project studies where to merge information: before feature extraction, between encoders and detection heads, or after local predictions. DAIR-V2X supplies the vehicle-infrastructure data; 5G communication motivates the perception-versus-bandwidth trade-off.

The repository includes PointPillars-style encoders, fusion modules, training scripts, archived experiment outputs, and the original project documents. **The current training and evaluation pipeline remains experimental.** Saved losses are prototype diagnostics; detection accuracy has not been established.

<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/s1-dark.svg?v=2"><img src=".github/assets/s1-light.svg?v=2" alt="01 / Pipeline. Share the view." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg?v=2"><img src=".github/assets/pipeline-light.svg?v=2" alt="Roadside and vehicle LiDAR, PointPillars encoders, feature fusion, and a detection head." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/s2-dark.svg?v=2"><img src=".github/assets/s2-light.svg?v=2" alt="02 / Fusion. Choose the merge." width="100%"></picture>

| Strategy | Merge point | Implementation |
|---|---|---|
| Early | Voxel inputs before a shared encoder | Concatenates vehicle and infrastructure voxels |
| Intermediate | Bird's-eye-view features | Concatenation followed by convolution |
| Late | Local prediction tensors | Averages classification and box outputs |
| Attention | Features weighted by source | Learns spatial weights for vehicle and infrastructure features |

The original `CooperativePointPillars` path uses self-attention and cross-attention in `src/models/fusion/intermediate_fusion.py`. The later `MediumCooperative` path contains the four variants above; its attention module uses convolutional source weighting. Lightweight and medium backbones explore smaller compute budgets.

<picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/s3-dark.svg?v=2"><img src=".github/assets/s3-light.svg?v=2" alt="03 / Experiments. Read the evidence." width="100%"></picture>

The following values come from [`comparison_summary.json`](cooperative_results/comparison_summary.json) and [`phase2_analysis_report.json`](cooperative_results/phase2_analysis_report.json). Each listed run records its best epoch as 10; the test report records eight samples.

| Run label | Saved validation loss | Saved test loss |
|---|---:|---:|
| Early | 0.194065 | 0.193012 |
| Intermediate | 0.170607 | 0.171752 |
| Late | 0.236121 | 0.236156 |
| Attention | 0.156895 | 0.156858 |

**These values do not measure 3D detection quality or establish a ranking of fusion strategies.** The medium training loss builds zero-valued classification and box targets instead of assigning ground-truth objects. Configuration inconsistencies also prevent confirmation that each archived label selected the intended model branch. AP, mAP, and road-safety improvements are not claimed.

<details>
<summary><b>Experiment files and plots</b></summary>

| Material | Location |
|---|---|
| Saved run summaries | [`cooperative_results/comparison_summary.json`](cooperative_results/comparison_summary.json) |
| Test, robustness, and efficiency analysis | [`cooperative_results/phase2_analysis_report.json`](cooperative_results/phase2_analysis_report.json) |
| Attention, bandwidth, and adaptive-fusion exploration | [`cooperative_results/phase3_advanced_report.json`](cooperative_results/phase3_advanced_report.json) |
| Per-run losses and curves | Timestamped folders in [`cooperative_results/`](cooperative_results/) |

The analysis scripts contain fallback and simulated paths, including simulated attention when extraction fails. Interpret plots alongside their generating scripts and JSON reports.

![Archived fusion experiment diagnostics; losses use placeholder targets.](cooperative_results/fusion_comparison.png)

</details>

## Repository map

```text
src/
  data/                    Dataset loading, preprocessing, augmentation
  models/backbones/        PointPillars-style encoder variants
  models/fusion/           Original attention-based feature fusion
  models/medium_cooperative.py   Four fusion variants
  training/                Original trainer and loss scaffold
scripts/                   Training, evaluation, and analysis entry points
configs/base.yaml          Dataset, model, and training settings
docker/                    CUDA image, dependencies, and Compose service
cooperative_results/       Archived reports, training statistics, and plots
docs/                      Project specification and presentation
viz/                       Prediction visualization scaffold
```

<details>
<summary><b>Environment and dataset setup</b></summary>

Use Linux or WSL2 with Docker, an NVIDIA GPU, and NVIDIA Container Toolkit. The Dockerfile uses Ubuntu 22.04, CUDA, Python 3.10, PyTorch, and Open3D. Dependency versions are not fully locked.

```bash
git clone https://github.com/OnsKoukiPro/Projet5G.git
cd Projet5G
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm cooperative-perception bash
```

Obtain DAIR-V2X from the [official project](https://github.com/AIR-THU/DAIR-V2X), following its access and licensing terms. Dataset files and trained weights are excluded from this repository.

The configured root is `/workspace/data/dair_v2x/synchronized`. It must contain matching, synchronized files in this layout:

```text
data/dair_v2x/synchronized/
  infrastructure-side/
    velodyne/<sample_id>.bin
    label/virtuallidar/<sample_id>.json
  vehicle-side/
    velodyne/<sample_id>.bin
    label/camera/<sample_id>.json
```

The current loader pairs files by identical sample IDs. Raw DAIR-V2X vehicle and infrastructure IDs require pairing and coordinate alignment before this layout is suitable. `scripts/dowload_dairv2x.sh` is a placeholder, not an automated downloader.

Inside the container, the original entry point is `python scripts/train.py`. Later experiments use `python scripts/train_medium.py` and `python scripts/train_all_fusion.py`; analysis entry points are `scripts/evaluate_fusion.py`, `scripts/phase2_analysis.py`, and `scripts/phase3_analysis.py`.

These are research entry points, not a verified reproduction recipe. Address the limitations below before starting new experiments. Scripts use absolute `/workspace` paths. Later scripts save to `/workspace/experiments`; mount a host directory there to retain new outputs. Archived reports retain their original paths, and checkpoints must be supplied separately for model-based analysis.

</details>

## Current limitations and next steps

- Replace placeholder training targets with ground-truth assignment, box decoding, and a validated AP@IoU 0.5/0.7 evaluation.
- Unify configuration: medium scripts pass a full configuration while the model reads `fusion`, `feature_dim`, and `head` at the top level. The supplied YAML nests these under `model`.
- Repair the experimental branches: late fusion calls an undefined `_make_predictions`; the attention branch sums source features before a convolution expecting twice the channel count.
- Validate cooperative pairing, calibration, and splits against DAIR-V2X metadata, including a vehicle-only baseline.
- Separate measured network costs from bandwidth estimates and simulated perturbations; pin dependencies and repeat experiments with fixed seeds.

## Project documents

- [Project specification (French, PDF)](docs/project-specification.pdf)
- [Final presentation (French, PowerPoint)](docs/presentation.pptx)

Team project by **Ons Kouki, Ahmed Houcine, and Wael Lahbib**, at INSAT, Université de Carthage.

**Stack:** Python | PyTorch | NumPy | Open3D | einops | Matplotlib | Docker | CUDA | DAIR-V2X.
