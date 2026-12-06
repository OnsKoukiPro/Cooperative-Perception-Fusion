<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/banner-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/banner-light.svg?v=r5" alt="Beyond one sensor. Cooperative automotive perception." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/stats-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/stats-light.svg?v=r5" alt="Two LiDAR sources, four fusion variants, 3D perception, ten archived epochs." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/s1-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/s1-light.svg?v=r5" alt="01 / Pipeline: share the view." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/pipeline-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/pipeline-light.svg?v=r5" alt="Vehicle and roadside LiDAR become BEV features, fused features, and detection tensors." width="100%"></picture>

Vehicle and roadside LiDAR feed PointPillars-style encoders. Four experimental variants merge inputs, BEV features, or local predictions.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/fusion-map-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/fusion-map-light.svg?v=r5" alt="Conceptual merge points for early, intermediate, late and attention fusion; branch selection unverified." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/s2-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/s2-light.svg?v=r5" alt="02 / Results: follow the archived runs." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/curves-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/curves-light.svg?v=r5" alt="Training loss across ten epochs for four archived run labels. Placeholder targets; not detection accuracy." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/losses-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/losses-light.svg?v=r5" alt="Saved validation and test loss for four archived run labels. Eight test samples." width="100%"></picture>

Archived diagnostics, **not detection accuracy or a fusion ranking**: training uses zero-valued targets; configuration inconsistencies leave branch selection unverified. [Evidence and limitations](docs/technical-notes.md).

| Run label | Validation loss | Test loss |
|---|---:|---:|
| Early | 0.194065 | 0.193012 |
| Intermediate | 0.170607 | 0.171752 |
| Late | 0.236121 | 0.236156 |
| Attention | 0.156895 | 0.156858 |

<details>
<summary><b>Fusion variants</b></summary>

| Variant | Merge point | Method |
|---|---|---|
| Early | Voxel inputs | Concatenate before shared encoder |
| Intermediate | BEV features | Concatenation + convolution |
| Late | Local predictions | Average class and box tensors |
| Attention | Source features | Learned spatial weighting |

Experimental implementations: [`src/models/medium_cooperative.py`](src/models/medium_cooperative.py). Original self/cross-attention: [`src/models/fusion/`](src/models/fusion/).

</details>

<details>
<summary><b>Run diagnostics and source data</b></summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/diagnostics-dark.svg?v=r5"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Projet5G/main/.github/assets/diagnostics-light.svg?v=r5" alt="Per-run training loss decreases and signed test minus validation gaps; placeholder-target diagnostics." width="100%"></picture>

Sources: [run summary](cooperative_results/comparison_summary.json), [test report](cooperative_results/phase2_analysis_report.json), per-run `training_stats.json`. Some advanced analyses use simulated fallbacks; see [technical notes](docs/technical-notes.md).

</details>

<details>
<summary><b>Run it</b></summary>

Linux / WSL2, Docker, NVIDIA GPU and Container Toolkit. Obtain [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) separately; data and weights are excluded.

```bash
git clone https://github.com/OnsKoukiPro/Projet5G.git
cd Projet5G
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm cooperative-perception bash
```

Research scaffold: fix targets and model configuration before new training. Dataset pairing, calibration, mounts, commands and known branch errors: [setup and technical notes](docs/technical-notes.md).

</details>

<details>
<summary><b>Project documents</b></summary>

[Specification (French, PDF)](docs/project-specification.pdf) · [Presentation (French, PowerPoint)](docs/presentation.pptx) · [Code and technical notes](docs/technical-notes.md)

</details>

Ons Kouki · Ahmed Houcine · Wael Lahbib. INSAT, Université de Carthage.
