# GaNsZO

GaNsZO builds on [MeZO](https://github.com/princeton-nlp/MeZO) and [HiZOO](https://github.com/Yanjun-Zhao/HiZOO), inheriting their zeroth-order (ZO) fine-tuning framework for large language models.

It fine-tunes LLMs using only forward passes (no back-propagation), and normalizes each update by an estimate of the directional Gauss-Newton curvature. It supports full-parameter, prefix-tuning, and LoRA fine-tuning, and can use different perturbation distributions (Gaussian, Rademacher, LOZO).

## Installation

```bash
conda env create -f env/env.yaml
conda activate mezo
```

## Usage

All runs go through `mezo.sh`. Below are examples on the SST-2 task.

```bash
# GaNsZO (full-parameter, prefix-tuning, and LoRA)
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo MODEL=facebook/opt-1.3b TASK=SST2 MODE=ft     LR=1e-2 EPS=1e-3 bash mezo.sh
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo MODEL=facebook/opt-1.3b TASK=SST2 MODE=prefix LR=1e-2 EPS=1e-1 bash mezo.sh
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo MODEL=facebook/opt-1.3b TASK=SST2 MODE=lora   LR=1e-2 EPS=1e-2 bash mezo.sh

# For Llama-3.1-8B
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo MODEL=meta-llama/Meta-Llama-3.1-8B TASK=SST2 MODE=ft LR=1e-2 EPS=1e-3 bash mezo.sh

# Other perturbation distributions
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo PERTURB_TYPE=Rademacher MODEL=facebook/opt-1.3b TASK=SST2 MODE=ft LR=1e-2 EPS=1e-3 bash mezo.sh
CUDA_VISIBLE_DEVICES=0 TRAINER=hzo PERTURB_TYPE=LOZO       MODEL=facebook/opt-1.3b TASK=SST2 MODE=ft LR=1e-2 EPS=1e-3 bash mezo.sh
```
