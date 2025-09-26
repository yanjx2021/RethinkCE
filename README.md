# What Scales in Cross-Entropy Scaling Law?
> Anonymous authors — ICLR 2026 submission  
> **Note:** This repository is anonymized for double-blind review. No author or affiliation information is included.

---

## Overview
This repository provides code for the paper *What Scales in Cross-Entropy Scaling Law?*.  
It contains scripts to evaluate language models, decompose cross-entropy into interpretable components, and reproduce the scaling and training-dynamics analyses in the paper.

---

## Data Preparation

⚠️ **Important:**  
Some datasets must be downloaded **manually** before running experiments. 
Please place them under a **local directory** (e.g. `local_dataset/`) and specify the path with `--dataset_local_dir`.
- **C4** (`allenai/c4/en`):
Download validation shards (e.g., `en/c4-validation.*.json.gz`) to
```
local_dataset/c4/en/
```
- **Pile-Uncopyrighted** (`monology/pile-uncopyrighted`):
Requires `val.jsonl.zst` and `test.jsonl.zst` under
```
local_dataset/pile-uncopyrighted/
```

Other datasets (Wikipedia, BookCorpus, CodeParrot, etc.) are loaded directly from HuggingFace Hub.  

---

## Repository Layout
```
.
├── run_observe.py          # Main script: ground-truth rank & cross-entropy
├── observe_score.py        # Compute full output softmax scores (all tokens)
├── requirements.txt        # Python dependencies (for reference only)
│
├── analysis/             
│   ├── scale.ipynb         # Scaling Analysis (Fig.7, Table 1,2)
│   ├── metrics_evolve.ipynb # Training dynamics (Fig.3, Fig.4, Fig.6)
│   └── confidence.ipynb    # Confidence traces (Fig.5)
│
└── scripts/
    ├── prepare.sh          # 32 models × {Wiki, C4, GitHub} → scale.ipynb
    ├── prepare_ckpt.sh     # Pythia checkpoints (0–100k) → metrics_evolve.ipynb
    └── prepare_trace.sh    # Pythia-70M @ 32k (Wiki) → confidence.ipynb
```

---

## Usage

### 1. Run Observations (main experiment)
```bash
python run_observe.py \
  --model_name EleutherAI/pythia-160m \
  --dataset_name allenai/c4/en \
  --dataset_local_dir ./local_datasets/c4 \
  --batch_size 1 \
  --total_num 1000 \
  --model_dtype auto \
  --overwrite
```

This script produces token-level **ground-truth ranks** and **cross-entropy values**.  

**Key arguments:**
- `--model_name` : HuggingFace model name (e.g., `EleutherAI/pythia-160m`)  
- `--dataset_name` : Dataset identifier (see below for supported list)  
- `--model_local_dir` : Path for local model files (optional)  
- `--dataset_local_dir` : Path for local dataset files (required for C4 & Pile)  
- `--batch_size` : Batch size (default 20)  
- `--total_num` : Number of samples (default 1000)  
- `--model_dtype` : bf16 / fp32 / fp16 / 8bit / 4bit / auto …  
- `--ckpt` : Model checkpoint (for training-step checkpoints)  
- `--device_map_auto` : If set, use `device_map="auto"`  

---

### 2. Run Score Observations (confidence analysis)
```bash
python observe_score.py \
  --model_name EleutherAI/pythia-70m \
  --dataset_name wikimedia/wikipedia/20231101.en \
  --batch_size "1" \
  --model_dtype "auto" \
  --revision step_32000 \
  --overwrite \
  --total_num 1000 
```

This script computes **full softmax scores for all tokens** (not just ground-truth).  
Used in **confidence.ipynb** (Fig.5).  

---

## Supported Datasets

Set `--dataset_name` to one of the following:


- **C4**: `allenai/c4/en` → requires local files under `local_dataset/allenai/c4/`
- **Wikipedia**: `wikimedia/wikipedia/20231101.en`
- **Pile-Uncopyrighted**: e.g. `monology/pile-uncopyrighted/ArXiv`, `.../Github`, `.../PubMed Central`
- **BookCorpus**: `bookcorpus/bookcorpus`
- **CodeParrot**: `codeparrot/codeparrot-clean-valid`
- **Math**: `EleutherAI/hendrycks_math/algebra` (other subsets available)
- **Law/Regulations**: `twang2218/chinese-law-and-regulations`, `HFforLegal/laws/fr`
- **Other demos**: `vicgalle/alpaca-gpt4`, `roneneldan/TinyStories`
---

## Reproducing Paper Figures

- **Scaling law (Fig.7, Table 1,2)** → run `scripts/prepare.sh`, then `analysis/scale.ipynb`  
- **Training dynamics (Fig.3, Fig.4, Fig.6)** → run `scripts/prepare_ckpt.sh`, then `analysis/metrics_evolve.ipynb`  
- **Confidence (Fig.5)** → run `scripts/prepare_trace.sh`, then `analysis/confidence.ipynb`  

---

## Citation (anonymous for review)
```bibtex
@inproceedings{anonymous2026rethinkce,
  title     = {What Scales in Cross-Entropy Scaling Law?},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```

---