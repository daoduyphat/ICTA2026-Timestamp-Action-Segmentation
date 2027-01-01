# TQT-m

Official implementation of the TQT-m pipeline for timestamp-supervised temporal action segmentation.

## Data Setup

1. Download the feature and label data following the instructions in the [TimestampActionSeg](https://github.com/ZheLi2020/TimestampActionSeg) repository.
2. Place the downloaded datasets under the `data/` directory (e.g., `data/gtea`, `data/breakfast`, `data/50salads`).

---

## Step 1: Pretraining

Run the following command to pretrain the backbone model (example for GTEA, split 1):

```bash
python main.py \
  --action train2_2 \
  --num_epochs 60 \
  --dataset gtea \
  --split 1 \
  --time_data 2025-06-27_14-00-00-A \
  --gen_type 23
```

- `time_data` specifies the run identifier for saving model checkpoints and logs.
- `gen_type > 0` enables evaluation after each epoch.
- Typically, 50–70 pretraining epochs are sufficient for Breakfast, GTEA, and 50Salads.

---

## Step 2: Iterative Training with Pseudo Labels

### Paper Settings

| Dataset   | Iteration | Step 2.1 (Pseudo-label Training) | Step 2.2 (Query Refinement) |
|-----------|-----------|----------------------------------|-----------------------------|
| Breakfast | 1         | 50 epochs                        | 10 epochs                   |
| GTEA      | 1         | 50 epochs                        | 20 epochs                   |
| 50Salads  | 1         | 50 epochs                        | 20 epochs                   |
| 50Salads  | 2         | 20 epochs                        | 20 epochs                   |

### 2.1 Pseudo-Label Training (50 Epochs)

```bash
python main7_1.py \
  --action train15_1 \
  --pre_time_data 2025-06-27_14-00-00-A \
  --num_epochs 50 \
  --split 1 \
  --dataset gtea \
  --tst_split test \
  --time_data 2025-06-27_14-00-00-B \
  --iter 0 \
  --baseline 1
```

- Loads the pretrained checkpoint from `pre_time_data`.
- Generates pseudo labels using the query module and trains for 50 epochs.
- Saves checkpoints under `time_data`, selecting the best epoch on the evaluation split.
- `--baseline 1` corresponds to the TQT setting described in the paper.

### 2.2 Query Refinement

```bash
python main.py \
  --action train2_2 \
  --num_epochs 5 \
  --dataset gtea \
  --split 1 \
  --gen_type 23 \
  --time_data 2025-06-27_14-00-00-A \
  --pretrain_weights models/gtea/margin_map_both2025-06-27_14-00-00-B/split_1/epoch-49.model \
  --iter 1
```

- Refines the query module starting from the Step 2.1 checkpoint (`--pretrain_weights`).
- Runs a short training phase to update the queries and improve pseudo-label quality.

### 2.3 Final Pseudo-Label Generation

Steps 2.1 and 2.2 can be repeated according to the paper settings above. To generate final pseudo labels without additional training:

```bash
python main7_1.py \
  --action train15_1 \
  --pre_time_data 2025-06-27_14-00-00-A \
  --split 1 \
  --dataset gtea \
  --tst_split test \
  --time_data 2025-06-27_14-00-00-C1 \
  --iter 0 \
  --baseline 1 \
  --stop 1
```

- Setting `--stop 1` generates pseudo labels only and skips training.

---

## Step 3: Training ASFormer with Pseudo Labels

Once the final pseudo labels are generated, train [ASFormer](https://github.com/ChinaYi/ASFormer) following its standard training protocol.
