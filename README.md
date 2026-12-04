# G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance

Official implementation of **G2GTS**, accepted at the **41st AAAI Conference on Artificial Intelligence (AAAI 2027)**.

**Yumi Lee\*, Seungyeon Rhee\*, Gyuri Byun, Jang-Hwan Choi†**

Ewha Womans University, Seoul, Republic of Korea

\* Equal contribution. † Corresponding author.

---

## Overview

**G2GTS (Grounding-to-Guidance Time-Series Forecasting)** is a role-aware multimodal forecasting framework that selectively integrates textual information into time-series forecasting.

G2GTS distinguishes factual grounding from predictive guidance and integrates them through a sequential fusion framework. The proposed Dual-Narrative Integration (DNI) loss and noise-aware gating mechanism facilitate cross-modal alignment and adaptive utilization of textual information.

## Framework

<p align="center">
  <img src="./figs/G2GTS_model.png" width="100%">
</p>

<p align="center">
  <em>Overview of the proposed G2GTS framework.</em>
</p>

## Environment Setup

### Requirements

- Linux
- CUDA 12.x (PyTorch CUDA 12.1 build)
- Python 3.11.11
- PyTorch 2.5.0

### Installation

Create and activate the Conda environment:

```bash
conda create -n g2gts python=3.11.11
conda activate g2gts
```

Install PyTorch:

```bash
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu121
```

Install additional dependencies:

```bash
pip install pandas scikit-learn patool tqdm sktime matplotlib reformer_pytorch transformers
```

## Run

To run the forecasting experiments:

```bash
bash ./scripts/main_forecast.sh
```

<!-- ## Citation

If you find our work useful in your research, please cite:

```bibtex
@inproceedings{lee2027g2gts,
  title={G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance},
  author={Lee, Yumi and Rhee, Seungyeon and Byun, Gyuri and Choi, Jang-Hwan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
``` -->