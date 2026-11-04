# Bayesian-LoRA vs. MonteCLoRA in PEFT

Experiments for the PEFT integration of Bayesian-LoRA as a LoRA variant
([huggingface/peft#3994](https://github.com/huggingface/peft/issues/3994),
[branch](https://github.com/moulelin/peft/tree/bayesian-lora-variant)).

## Setup

- Model: Llama-2-7B (`meta-llama/Llama-2-7b-hf`), bf16
- Adapters only on `q_proj` and `v_proj` (PEFT's default targets for Llama), r=8, alpha=8, dropout 0.05; no adapters on other modules
- AdamW, lr 5e-4, weight decay 0.1, batch size 8, no label smoothing
- ARC-Easy 760 steps, ARC-Challenge 380 steps; two protocols, both applied identically to the two methods:
  - *final checkpoint*: train on the full training split, report the last checkpoint
  - *early stopping*: hold out 10% of the training split, evaluate it every 10% of training, report the checkpoint with the lowest hold-out NLL
- Evaluation: official test split, next-token logits over the answer labels, average of 10 MC samples
- Bayesian-LoRA: `BayesianLoraConfig(inducing_rows=8, inducing_cols=8, prior_sd=1.0, sqrt_width_scaling=False, init_lambda=0.01)`, KL weight 0.2 / steps per epoch
- MonteCLoRA: `MontecloraConfig()` defaults, loss from `_get_monteclora_loss()`
- Single seed (0)

## Results (test split)

| Dataset | Method | #Params | Protocol | Selected step | ACC ↑ | ECE ↓ | NLL ↓ |
|:--|:--|:-:|:--|:-:|:-:|:-:|:-:|
| ARC-Easy | MonteCLoRA | 4.20M | final checkpoint | 760 | 84.0 | 10.0 | 0.617 |
| | Bayesian-LoRA | 4.42M | final checkpoint | 760 | 83.2 | 1.7 | 0.481 |
| | MonteCLoRA | 4.20M | early stopping | 228 | 84.8 | 1.6 | 0.451 |
| | Bayesian-LoRA | 4.42M | early stopping | 684 | 82.6 | 1.2 | 0.487 |
| ARC-Challenge | MonteCLoRA | 4.20M | final checkpoint | 380 | 64.2 | 21.9 | 1.247 |
| | Bayesian-LoRA | 4.42M | final checkpoint | 380 | 63.5 | 7.4 | 0.964 |
| | MonteCLoRA | 4.20M | early stopping | 228 | 65.1 | 5.6 | 0.894 |
| | Bayesian-LoRA | 4.42M | early stopping | 304 | 61.9 | 4.8 | 0.977 |

With early stopping, the two methods are comparable. Without it, MonteCLoRA becomes overconfident later in training, while
Bayesian-LoRA stays calibrated (its final and early-stopped checkpoints are close).

## Files

- `logs/`, `results/`: final-checkpoint runs (logs and JSON results, validation and test, deterministic and MC); the first line of each log is the exact command
- `logs/early_stopping/`, `results/early_stopping/`: early-stopping runs (JSON key `test_best`)
- `run_cls.py`: training and evaluation script (`clora.py` is an optional helper it imports)

## Reproduce

Install PEFT from the branch above, then for example (final checkpoint):

```bash
python run_cls.py --task arc_e --seed 0 --full_train --steps 760 --n_mc 10 --label_smoothing 0 \
  --method bayes --no_width_scaling --prior_sd 1.0 --inducing 8 --init_lambda 0.01 \
  --targets q_proj,v_proj --out results/BL_arc_e.json

python run_cls.py --task arc_e --seed 0 --full_train --steps 760 --n_mc 10 --label_smoothing 0 \
  --method monteclora --targets q_proj,v_proj --out results/MonteCLoRA_arc_e.json
```

Early stopping: drop `--full_train` and add `--eval_every_steps 76` (ARC-Easy) or `--eval_every_steps 38` (ARC-Challenge).

Monte Carlo prediction uses `peft.helpers.enable_probabilistic_sampling(model)`.
