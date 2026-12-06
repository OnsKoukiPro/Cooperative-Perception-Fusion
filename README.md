<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-banner-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-banner-light.svg" alt="Cooperative Perception ? LiDAR Fusion for Autonomous Driving" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-stats-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-stats-light.svg" alt="Two LiDAR sources, four fusion variants, 3D perception, ten archived epochs." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-s1-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-s1-light.svg" alt="01 / Pipeline: share the view." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-pipeline-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-pipeline-light.svg" alt="Vehicle and roadside LiDAR become BEV features, fused features, and detection tensors." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-fusion-map-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-fusion-map-light.svg" alt="Conceptual merge points for early, intermediate, late and attention fusion; branch selection unverified." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-s2-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-s2-light.svg" alt="02 / Results: follow the archived runs." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-curves-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-curves-light.svg" alt="Training loss across ten epochs for four archived run labels. Placeholder targets; not detection accuracy." width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-losses-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-losses-light.svg" alt="Saved validation and test loss for four archived run labels. Eight test samples." width="100%"></picture>

> **Research diagnostics only.** Zero-valued training targets; fusion branch selection unverified. These losses do not establish detection accuracy or rank fusion strategies. [Technical notes](docs/technical-notes.md).



<details>
<summary><b>Run diagnostics and source data</b></summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-diagnostics-dark.svg"><img src="https://raw.githubusercontent.com/OnsKoukiPro/Cooperative-Perception-Fusion/main/.github/assets/readme-v9-diagnostics-light.svg" alt="Per-run training loss decreases and signed test minus validation gaps; placeholder-target diagnostics." width="100%"></picture>

Sources: [run summary](cooperative_results/comparison_summary.json), [test report](cooperative_results/phase2_analysis_report.json), per-run `training_stats.json`. Some advanced analyses use simulated fallbacks; see [technical notes](docs/technical-notes.md).

</details>

<details>
<summary><b>Run it</b></summary>

Linux / WSL2, Docker, NVIDIA GPU and Container Toolkit. Obtain [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) separately; data and weights are excluded.

```bash
git clone https://github.com/OnsKoukiPro/Cooperative-Perception-Fusion.git
cd Cooperative-Perception-Fusion
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm cooperative-perception bash
```

Research scaffold: fix targets and model configuration before new training. Dataset pairing, calibration, mounts, commands and known branch errors: [setup and technical notes](docs/technical-notes.md).

</details>

<details>
<summary><b>Project documents</b></summary>

[Specification (French, PDF)](docs/project-specification.pdf) Â· [Presentation (French, PowerPoint)](docs/presentation.pptx) Â· [Code and technical notes](docs/technical-notes.md)

</details>
