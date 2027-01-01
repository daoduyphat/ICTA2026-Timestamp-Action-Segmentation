# Closing the Gap: High-Precision Action Segmentation with Minimal Timestamp Supervision

Official repository for the paper presented at **ICTA 2026** (*Lecture Notes in Networks and Systems*, Springer, Hai Phong, Vietnam).

**Authors:** Ha Vu Minh Duc<sup>a</sup>, Nguyen Xuan Minh<sup>b</sup>, Le Anh Tu<sup>b</sup>, **Dao Duy Phat**<sup>b</sup>, Kim Dinh Thai<sup>b</sup>, Le Xuan Hai<sup>b</sup>, and Duc Quynh Hoang<sup>c,*</sup>

- <sup>a</sup> VNU University of Science, Hanoi, Vietnam
- <sup>b</sup> VNU International School, Hanoi, Vietnam
- <sup>c</sup> Thai Nguyen University of Information and Communication Technology, Vietnam

---

## Overview

This repository provides the PyTorch implementation of a data-centric framework for **timestamp-supervised temporal action segmentation** that generates high-precision pseudo-labels without requiring predefined cluster counts. Training a lightweight **MS-TCN** backbone on the refined pseudo-labels bridges the performance gap toward resource-intensive fully-supervised transformers while substantially outperforming prior timestamp-supervised clustering baselines.

### Key Contributions
- **DP-Means Structure Discovery**: Nonparametric temporal clustering ($\lambda = 3.5$) that adaptively estimates segment counts and extracts representative medoid anchors across videos of varying length without fixed $k$.
- **Pseudo-Label Ensembling (PLE)**: Strict dual-axis consensus combining three complementary clustering algorithms (*Energy Function*, *Constrained K-Medoids*, and *Temporal AGNES*) across two I3D feature modalities (1024D and 2048D), achieving **>99.7%** pseudo-label accuracy.
- **Iterative Clustering (IC)**: Controlled boundary refinement and label propagation around reliable anchors (stopping criteria: label consistency $< 10^{-3}$, relative energy change $\delta = 10^{-4}$, $R_{\max} = 50$; typical convergence in 15–25 iterations).
- **Composite Optimization Objective**: $L = L_{ce} + \lambda L_{tmp} + \beta L_{ent} + \gamma L_{cmp}$ with $\lambda = 0.15$ (temporal smoothing), $\beta = 0.075$ (entropy), and $\gamma = 0.15$ (compactness) over an 80-epoch schedule (50 epochs PLE anchors + 30 epochs IC refinement).

---

## Datasets

Experiments are conducted on two standard cooking action segmentation benchmarks using pretrained **I3D** features (following the MS-TCN protocol):

| Dataset | Year | Duration | Videos | Segments | Actions | Domain | View | Protocol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GTEA** | 2011 | 0.4 h | 28 | 0.5 K | 11 | Cooking | Egocentric | 4-fold CV |
| **50Salads** | 2013 | 5.5 h | 50 | 0.9 K | 17 | Cooking | Top-view | 5-fold CV |

---

## Repository Structure

```text
.
├── TQT-m/                     # Modified TQT baseline & evaluation scripts
│   ├── README.md              # Module-specific usage instructions
│   ├── batch_gen.py           # Data loading & batch generation
│   ├── decoder.py             # Temporal decoding utilities
│   ├── eval.py                # Frame-wise Acc, Edit, and F1@{10,25,50} evaluation
│   ├── main.py                # Training & inference entry point
│   ├── main7_1.py             # Experimental training variant
│   └── model.py               # Model architecture
├── TSASPC-m/                  # Three-stage DP-Means / PLE / IC pipeline & MS-TCN training
│   ├── README.md              # Module-specific usage instructions
│   ├── batch_gen.py           # Data loading & batch generation
│   ├── eval.py                # Evaluation metrics
│   ├── generate_pseudo.py     # Pseudo-label generation (DP-Means & clustering)
│   ├── intersection_pseudo.py # Strict consensus ensembling (PLE)
│   ├── main.py                # Training & inference entry point
│   ├── model.py               # MS-TCN backbone & composite loss
│   └── requirements.txt       # Python dependencies
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/daoduyphat/ICTA2026-Timestamp-Action-Segmentation.git
cd ICTA2026-Timestamp-Action-Segmentation
pip install -r TSASPC-m/requirements.txt
```

---

## Usage

For dataset paths, exact CLI flags, and fold configurations, refer to the module guides:
- [`TSASPC-m/README.md`](TSASPC-m/README.md) — pseudo-label generation, strict consensus ensembling, and MS-TCN training (Adam, `lr=0.0006`, 80 epochs).
- [`TQT-m/README.md`](TQT-m/README.md) — modified TQT baseline training and evaluation.

---

## Experimental Results

### Pseudo-Label Quality (Table 2)

| Method | GTEA Acc | GTEA Label Rate | 50Salads Acc | 50Salads Label Rate |
| :--- | :---: | :---: | :---: | :---: |
| Energy Function | 0.78696 | 0.86677 | 0.842190 | 0.869441 |
| Constrained K-Medoids | 0.82749 | 0.80775 | 0.861835 | 0.750658 |
| Temporal AGNES | 0.83513 | 0.79545 | 0.871948 | 0.774598 |
| **PLE (Ours)** | **0.99760** | **0.99830** | **0.99999** | **0.99891** |

### Action Segmentation Performance (Table 3)

| Dataset | Method | Acc | Edit | F1@10 | F1@25 | F1@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GTEA** | Temporal AGNES | 71.67 | 76.23 | 82.96 | 80.46 | 63.39 |
| | Constrained K-Medoids | 72.00 | 79.10 | 84.77 | 81.60 | 67.80 |
| | Energy Function | 68.66 | 78.22 | 83.92 | 81.37 | 64.30 |
| | MS-TCN++ *(fully sup.)* | 80.10 | 83.50 | 88.80 | 85.70 | 76.00 |
| | ASFormer *(fully sup.)* | 79.70 | 84.60 | 90.10 | 88.80 | 79.20 |
| | C2F-TCN *(fully sup.)* | 80.80 | 86.40 | 90.30 | 88.80 | 77.70 |
| | BIT *(fully sup.)* | 82.00 | 92.60 | 94.80 | 92.80 | 82.60 |
| | DiffAct *(fully sup.)* | 82.20 | 89.60 | 92.50 | 91.50 | 84.70 |
| | TQT *(timestamp sup.)* | 69.38 | 76.82 | 81.71 | 78.36 | 62.82 |
| | **Ours (timestamp sup.)** | **77.29** | **80.88** | **86.68** | **84.47** | **72.98** |
| **50Salads** | Temporal AGNES | 73.22 | 66.40 | 73.01 | 69.05 | 58.23 |
| | Constrained K-Medoids | 76.75 | 68.95 | 76.51 | 72.57 | 62.76 |
| | Energy Function | 73.61 | 68.54 | 75.19 | 72.16 | 60.10 |
| | MS-TCN++ *(fully sup.)* | 83.70 | 74.30 | 80.70 | 78.50 | 70.10 |
| | ASFormer *(fully sup.)* | 85.60 | 79.60 | 85.10 | 83.40 | 76.00 |
| | C2F-TCN *(fully sup.)* | 84.90 | 76.40 | 84.30 | 81.80 | 72.60 |
| | LTContext *(fully sup.)* | 87.70 | 83.20 | 89.40 | 87.70 | 82.00 |
| | DiffAct *(fully sup.)* | 88.90 | 85.00 | 90.10 | 89.20 | 83.70 |
| | TQT *(timestamp sup.)* | 74.77 | 70.41 | 78.05 | 74.93 | 64.00 |
| | **Ours (timestamp sup.)** | **81.06** | **70.35** | **77.52** | **75.09** | **67.27** |

### Ablation: Impact of DP-Means (Table 4)

| Dataset | DP-Means | Acc | Edit | F1@10 | F1@25 | F1@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GTEA** | &#10007; | 70.10 | 77.20 | 83.70 | 79.80 | 65.40 |
| | &#10003; | **77.29** | **80.88** | **86.68** | **84.47** | **72.98** |
| **50Salads** | &#10007; | 78.60 | 70.10 | 77.30 | 74.70 | 63.70 |
| | &#10003; | **81.06** | **70.35** | **77.52** | **75.09** | **67.27** |

---

## Citation

```bibtex
@inproceedings{ha2026closing,
  title     = {Closing the Gap: High-Precision Action Segmentation with Minimal Timestamp Supervision},
  author    = {Ha, Vu Minh Duc and Nguyen, Xuan Minh and Le, Anh Tu and Dao, Duy Phat and Kim, Dinh Thai and Le, Xuan Hai and Hoang, Duc Quynh},
  booktitle = {Proceedings of ICTA 2026},
  series    = {Lecture Notes in Networks and Systems (LNNS)},
  publisher = {Springer},
  year      = {2026},
  address   = {Hai Phong, Vietnam}
}
```

---

## License

This project is released under the terms of the [LICENSE](LICENSE) file.
