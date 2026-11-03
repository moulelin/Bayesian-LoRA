# Bayesian-LoRA vs. MonteCLoRA in PEFT

Experiments for the PEFT integration of Bayesian-LoRA as a LoRA variant
([huggingface/peft#3994](https://github.com/huggingface/peft/issues/3994),
[branch](https://github.com/moulelin/peft/tree/bayesian-lora-variant)).

## Setup

- Model: Llama-2-7B (`meta-llama/Llama-2-7b-hf`), bf16
- Adapters only on `q_proj` and `v_proj` (PEFT's default targets for Llama), r=8, alpha=8, dropout 0.05; no adapters on other modules
- AdamW, lr 5e-4, weight decay 0.1, batch size 8, no label smoothing
- Full training split; ARC-Easy 760 steps, ARC-Challenge 380 steps; final checkpoint reported
- Evaluation: official test split, next-token logits over the answer labels, average of 10 MC samples
- Bayesian-LoRA: `BayesianLoraConfig(inducing_rows=8, inducing_cols=8, prior_sd=1.0, sqrt_width_scaling=False, init_lambda=0.01)`, KL weight 0.2 / steps per epoch
- MonteCLoRA: `MontecloraConfig()` defaults, loss from `_get_monteclora_loss()`
- Single seed (0)

## Results (test split)

| Dataset | Method | #Params | ACC ↑ | ECE ↓ | NLL ↓ |
|:--|:--|:-:|:-:|:-:|:-:|
| ARC-Easy | MonteCLoRA | 4.20M | **84.0** | 10.0 | 0.617 |
| | Bayesian-LoRA | 4.42M | 83.2 | **1.7** | **0.481** |
| ARC-Challenge | MonteCLoRA | 4.20M | **64.2** | 21.9 | 1.247 |
| | Bayesian-LoRA | 4.42M | 63.5 | **7.4** | **0.964** |

## Files

- `logs/`: training logs; the first line of each file is the exact command
- `results/`: JSON results (validation and test, deterministic and MC)
- `run_cls.py`: training and evaluation script (`clora.py` is an optional helper it imports)

## Reproduce

Install PEFT from the branch above, then for example:

```bash
python run_cls.py --task arc_e --seed 0 --full_train --steps 760 --n_mc 10 --label_smoothing 0 \
  --method bayes --no_width_scaling --prior_sd 1.0 --inducing 8 --init_lambda 0.01 \
  --targets q_proj,v_proj --out results/BL_arc_e.json

python run_cls.py --task arc_e --seed 0 --full_train --steps 760 --n_mc 10 --label_smoothing 0 \
  --method monteclora --targets q_proj,v_proj --out results/MonteCLoRA_arc_e.json
```
