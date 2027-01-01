# Closing the Gap: High-Precision Action Segmentation with Minimal Timestamp Supervision

[![Venue](https://img.shields.io/badge/Venue-ICTA%202026-0056b3.svg)](#citation)
[![Series](https://img.shields.io/badge/Springer-LNNS-1f6f8b.svg)](#citation)
[![Framework](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-See%20LICENSE-555555.svg)](LICENSE)

Official implementation repository for the paper presented at **ICTA 2026** (Springer *Lecture Notes in Networks and Systems*, Hai Phong, Vietnam).

**Authors:**  
Ha Vu Minh Duc, Nguyen Xuan Minh, Le Anh Tu, **Dao Duy Phat**, Kim Dinh Thai, Le Xuan Hai, and Hoang Duc Quynh

**Affiliation:**  
[AIoT Laboratory](https://iti.vnu.edu.vn/en/embedded-systems-laboratory-and-iot/), International School, Vietnam National University, Hanoi (VNU-IS) & VNU Information Technology Institute (VNU-ITI)

---

## Overview

This repository provides the PyTorch implementation of a timestamp-supervised temporal action segmentation framework combining **I3D** visual features and **MS-TCN**, designed to achieve high-precision frame-level segmentation under minimal timestamp annotation.

### Key Results

| Dataset | Metric / Highlight | Improvement vs. TQT Baseline |
| --- | :---: | :---: |
| **GTEA** | **77.29%** | **+7.91%** |
| **50Salads** | **81.06%** | **+6.29%** |
| Pseudo-label quality | **>99.7%** accuracy | &mdash; |

---

## Repository Structure

```text
ICTA2026-Timestamp-Action-Segmentation/
├── TQT-m/                     # Modified TQT baseline
│   ├── README.md              # Module-specific instructions
│   ├── batch_gen.py           # Data loading & batch generation
│   ├── decoder.py             # Sequence decoding utilities
│   ├── eval.py                # Evaluation metrics
│   ├── main.py                # Training & inference entry point
│   ├── main7_1.py             # Experimental variant
│   └── model.py               # Model architecture
├── TSASPC-m/                  # Modified TSASPC / pseudo-labeling module
│   ├── README.md              # Module-specific instructions
│   ├── batch_gen.py           # Data loading & batch generation
│   ├── eval.py                # Evaluation metrics
│   ├── generate_pseudo.py     # Pseudo-label generation
│   ├── intersection_pseudo.py # Intersection-based pseudo-label refinement
│   ├── main.py                # Training & inference entry point
│   ├── model.py               # Model architecture
│   └── requirements.txt       # Python dependencies
├── LICENSE
└── README.md
```

---

## Getting Started

Please refer to the module-specific guides for dataset paths, training commands, and evaluation details:

- [`TSASPC-m/README.md`](TSASPC-m/README.md) — dependencies listed in [`TSASPC-m/requirements.txt`](TSASPC-m/requirements.txt)
- [`TQT-m/README.md`](TQT-m/README.md)

Basic environment setup:

```bash
git clone https://github.com/daoduyphat/ICTA2026-Timestamp-Action-Segmentation.git
cd ICTA2026-Timestamp-Action-Segmentation
pip install -r TSASPC-m/requirements.txt
```

---

## Citation

If you find this code or research useful in your work, please cite:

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

## Contact

For questions regarding this repository or collaboration, please visit [daoduyphat.github.io](https://daoduyphat.github.io) or contact **Dao Duy Phat** at `daoduyphat066@gmail.com`.