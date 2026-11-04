"""
Accuracy / calibration benchmark for the PEFT Bayesian-LoRA variant vs. LoRA (MAP) and C-LoRA.

Six commonsense tasks of the Bayesian-LoRA paper (Llama-2-7B): WG-S, WG-M, ARC-C, ARC-E, OBQA, BoolQ.
All methods share the same prompts (Laplace-LoRA zero-shot templates, next-token logits over the label
tokens), the same data split and the same selection rule:

  train   = official train split minus a seeded 10% hold-out
  select  = that 10% hold-out; the checkpoint with the lowest hold-out NLL is kept (paper: "early stopping
            selects the checkpoint with the lowest validation NLL ... applied uniformly to all methods")
  report  = official validation split (labels of the WinoGrande / BoolQ test splits are not public)

Recipes:
  lora   : paper Table 9 (AdamW 5e-4, wd 0.1, eps 1e-5, MultiStepLR [4,6] x0.1, 10 epochs, bs 16/8,
           label smoothing 0.1), r=8, alpha=8, dropout 0.05, targets q_proj,k_proj,lm_head
  bayes  : same as lora + BayesianLoraConfig(9x9 inducing, defaults) + KL * 0.2/steps_per_epoch,
           MC prediction with N=4 samples (peft.helpers.enable_probabilistic_sampling)
  clora  : official C-LoRA recipe (github.com/ahra99/c_lora, scripts/ctx/ctx_all.sh): AdamW 1e-4, linear
           schedule with 6% warmup, bs 4, 1500 steps (2000 on WG-M), r=8, alpha=16, dropout 0, targets
           q_proj,v_proj,lm_head, per-dataset NLL scale, extra SGD optimizer on the contextual nets, MC with M=10
"""

import argparse
import contextlib
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from peft import BayesianLoraConfig, LoraConfig, MontecloraConfig, PeftModel, get_peft_model
from peft.helpers import enable_probabilistic_sampling

import clora as clora_lib

TASKS = ["wg_s", "wg_m", "arc_c", "arc_e", "obqa", "boolq"]

PROMPT_MC = """Return the label of the correct answer for the question below.

Question: {question}
Choices:
{choices}
Answer:"""

PROMPT_BOOLQ = """Read the passage below and answer the question with the words 'True' or 'False'.

Passage: {passage}
Question: {question}
Answer (True or False):"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["lora", "bayes", "clora", "monteclora"], required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--out", default="")
    # debug knobs
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_eval", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0, help="override (lora/bayes)")
    p.add_argument("--steps", type=int, default=0, help="override (clora)")
    p.add_argument("--checks", action="store_true", help="run PEFT integration checks at the end")
    # Bayesian-LoRA tuning knobs (defaults = paper / previous behaviour)
    p.add_argument("--targets", default="q_proj,k_proj,lm_head", help="lora: LoRA targets; bayes: Bayesian targets")
    p.add_argument("--plain_targets", default="", help="bayes/monteclora: extra targets with plain LoRA (second adapter)")
    p.add_argument("--prior_sd", type=float, default=0.1)
    p.add_argument("--no_width_scaling", action="store_true")
    p.add_argument("--max_lambda", type=float, default=0.03)
    p.add_argument("--init_lambda", type=float, default=1e-3)
    p.add_argument("--max_inducing_sd", type=float, default=0.1)
    p.add_argument("--rand_init", action="store_true", help="init_lora_weights=False (paper)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--bayes_lr_mult", type=float, default=1.0, help="lr multiplier for the lora_bayesian_* params")
    p.add_argument("--kl_weight", type=float, default=0.2, help="KL coefficient = kl_weight / steps_per_epoch")
    p.add_argument("--n_mc", type=int, default=4)
    p.add_argument("--eval_every_epochs", type=int, default=2)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--inducing", type=int, default=9, help="inducing_rows = inducing_cols")
    p.add_argument("--eval_every_steps", type=int, default=0, help="overrides eval_every_epochs")
    p.add_argument("--full_train", action="store_true",
                   help="train on the full official train split, no held-out selection; report the final checkpoint on "
                        "the official validation and test splits")
    p.add_argument("--clora_shared", action="store_true",
                   help="clora: use the shared recipe (same targets/alpha/dropout/optimizer/schedule/bs/steps/LS as bayes)")
    return p.parse_args()


# ----------------------------------------------------------------------------------------------- data

LETTERS = "ABCDE"


def _norm_label(l):
    return LETTERS[int(l) - 1] if l.isdigit() else l


TEST = {}  # task -> official test split (when labelled)


def load_task(task):
    """returns (train, report, labels) with examples as (prompt, class_index)"""
    if task in ("wg_s", "wg_m"):
        ds = load_dataset("allenai/winogrande", f"winogrande_{task[-1]}")

        def conv(split):
            return [
                (PROMPT_MC.format(question=e["sentence"], choices=f"A) {e['option1']}\nB) {e['option2']}"), int(e["answer"]) - 1)
                for e in split
            ]

        return conv(ds["train"]), conv(ds["validation"]), ["A", "B"]
    if task in ("arc_c", "arc_e"):
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge" if task == "arc_c" else "ARC-Easy")

        def conv(split):
            out = []
            for e in split:
                letters = [_norm_label(l) for l in e["choices"]["label"]]
                choices = "\n".join(f"{l}) {c}" for l, c in zip(letters, e["choices"]["text"]))
                out.append((PROMPT_MC.format(question=e["question"], choices=choices), LETTERS.index(_norm_label(e["answerKey"]))))
            return out

        TEST[task] = conv(ds["test"])
        return conv(ds["train"]), conv(ds["validation"]), list(LETTERS)
    if task == "obqa":
        ds = load_dataset("allenai/openbookqa", "main")

        def conv(split):
            out = []
            for e in split:
                choices = "\n".join(f"{l}) {c}" for l, c in zip(e["choices"]["label"], e["choices"]["text"]))
                out.append((PROMPT_MC.format(question=e["question_stem"], choices=choices), LETTERS.index(e["answerKey"])))
            return out

        TEST[task] = conv(ds["test"])
        return conv(ds["train"]), conv(ds["validation"]), list("ABCD")
    if task == "boolq":
        ds = load_dataset("google/boolq")

        def conv(split):
            # keep the end of long passages (paper App. C.3: passages are truncated from the left)
            return [(PROMPT_BOOLQ.format(passage=e["passage"][-1024:], question=e["question"]), int(e["answer"])) for e in split]

        return conv(ds["train"]), conv(ds["validation"]), ["False", "True"]
    raise ValueError(task)


def label_token_ids(tok, labels):
    base = tok("Answer:", add_special_tokens=False).input_ids
    ids = []
    for l in labels:
        full = tok(f"Answer: {l}", add_special_tokens=False).input_ids
        assert full[: len(base)] == base and len(full) == len(base) + 1, (l, full, base)
        ids.append(full[-1])
    assert len(set(ids)) == len(ids)
    return torch.tensor(ids)


def batches(examples, bs, shuffle, rng=None):
    idx = list(range(len(examples)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [examples[j] for j in idx[i : i + bs]]
        yield [c[0] for c in chunk], torch.tensor([c[1] for c in chunk])


def class_logits(model, tok, prompts, target_ids):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
    out = model(**enc, logits_to_keep=1)  # left padding: last position is the last prompt token
    return out.logits[:, -1, :][:, target_ids].float()


# ----------------------------------------------------------------------------------------------- metrics


def ece_score(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return ece


def metrics(probs, labels):
    return {
        "acc": (probs.argmax(1) == labels).float().mean().item() * 100,
        "ece": ece_score(probs, labels) * 100,
        "nll": F.nll_loss(probs.clamp_min(1e-12).log(), labels).item(),
        "conf": probs.max(1).values.mean().item() * 100,  # mean confidence; conf > acc = overconfident
    }


@contextlib.contextmanager
def monteclora_sampling(model):
    layers = [m for m in model.modules() if hasattr(m, "lora_monteclora_sampler")]
    samplers = [s for m in layers for s in m.lora_monteclora_sampler.values()]
    for m in layers + samplers:
        m.training = True
    try:
        yield
    finally:
        for m in layers + samplers:
            m.training = False


@torch.no_grad()
def evaluate(model, tok, examples, target_ids, n_mc, method, bs=32):
    """n_mc = 0: deterministic point estimate / posterior mean; n_mc > 0: average of n_mc sampled predictions."""
    model.eval()
    P, Y = [], []
    for prompts, y in batches(examples, bs, False):
        if n_mc == 0:
            p = class_logits(model, tok, prompts, target_ids).softmax(-1)
        else:
            if method == "bayes":
                ctx = enable_probabilistic_sampling(model)
            elif method == "monteclora":
                ctx = monteclora_sampling(model)
            else:
                ctx = clora_lib.sampling(model)
            with ctx:
                p = torch.stack([class_logits(model, tok, prompts, target_ids).softmax(-1) for _ in range(n_mc)]).mean(0)
        P.append(p.cpu())
        Y.append(y)
    return metrics(torch.cat(P), torch.cat(Y))


# ----------------------------------------------------------------------------------------------- main


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")

    train_all, report, labels = load_task(args.task)
    target_ids = label_token_ids(tok, labels).cuda()
    split_rng = random.Random(1234 + args.seed)
    idx = list(range(len(train_all)))
    split_rng.shuffle(idx)
    n_sel = 0 if args.full_train else max(1, len(idx) // 10)
    select = [train_all[i] for i in idx[:n_sel]]
    train = [train_all[i] for i in idx[n_sel:]]
    test = TEST.get(args.task, [])
    if args.max_train:
        train = train[: args.max_train]
    if args.max_eval:
        select, report, test = select[: args.max_eval], report[: args.max_eval], test[: args.max_eval]

    m = args.method
    if m in ("lora", "bayes", "monteclora"):
        common = dict(r=8, lora_alpha=8, lora_dropout=0.05, task_type="CAUSAL_LM")
        targets = [t for t in args.targets.split(",") if t]
        if m == "bayes":
            bcfg = BayesianLoraConfig(inducing_rows=args.inducing, inducing_cols=args.inducing, prior_sd=args.prior_sd, sqrt_width_scaling=not args.no_width_scaling,
                                      max_lambda=args.max_lambda, init_lambda=args.init_lambda,
                                      max_inducing_sd=args.max_inducing_sd)
            plain = [t for t in args.plain_targets.split(",") if t]
            adapters = []
            model = None
            if plain:
                model = get_peft_model(base, LoraConfig(target_modules=plain, **common), adapter_name="plain")
                adapters.append("plain")
            bl = LoraConfig(target_modules=targets, bayesian_lora_config=bcfg, init_lora_weights=not args.rand_init, **common)
            if model is None:
                model = get_peft_model(base, bl, adapter_name="bayes")
            else:
                model.add_adapter("bayes", bl)
            adapters.append("bayes")
            model.base_model.set_adapter(adapters)
        elif m == "monteclora":
            mc = LoraConfig(target_modules=targets, monteclora_config=MontecloraConfig(), **common)
            plain = [t for t in args.plain_targets.split(",") if t]
            if plain:
                model = get_peft_model(base, LoraConfig(target_modules=plain, **common), adapter_name="plain")
                model.add_adapter("mc", mc)
                model.base_model.set_adapter(["plain", "mc"])
            else:
                model = get_peft_model(base, mc)
        else:
            model = get_peft_model(base, LoraConfig(target_modules=targets, **common))
        bs = 16 if args.task in ("wg_s", "wg_m", "boolq") else 8
        epochs = args.epochs or 10
        steps_per_epoch = math.ceil(len(train) / bs)
        total_steps = args.steps or epochs * steps_per_epoch
        bayes_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_bayesian" in n]
        other_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_bayesian" not in n]
        groups = [{"params": other_p}] + ([{"params": bayes_p, "lr": args.lr * args.bayes_lr_mult}] if bayes_p else [])
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-5, weight_decay=0.1)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[4 * steps_per_epoch, 6 * steps_per_epoch], gamma=0.1)
        eval_every = args.eval_every_steps or args.eval_every_epochs * steps_per_epoch
        n_mc_eval = args.n_mc if m in ("bayes", "monteclora") else 0
        label_smoothing, nl_scale = args.label_smoothing, 1.0
        kl_coef = args.kl_weight / steps_per_epoch
        opt2 = sched2 = None
    else:
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "lm_head"], task_type="CAUSAL_LM"))
        clora_lib.convert(model)
        bs = 4
        total_steps = args.steps or (2000 if args.task == "wg_m" else 1500)
        steps_per_epoch = math.ceil(len(train) / bs)
        from transformers import get_linear_schedule_with_warmup

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
        kllr = {"wg_s": 0.015, "boolq": 0.015, "wg_m": 0.02}.get(args.task, 0.01)
        opt2 = torch.optim.SGD(clora_lib.ctx_params(model), lr=kllr)
        sched2 = get_linear_schedule_with_warmup(opt2, int(0.06 * total_steps), total_steps)
        eval_every = max(1, total_steps // 6)
        n_mc_eval = 10
        label_smoothing = 0.0
        nl_scale = {"wg_s": 2, "wg_m": 4, "obqa": 2, "boolq": 2}.get(args.task, 1)
        # KL re-weighting of the official code (bayes_gamma=8)
        kl_M = max(1, int(100 * (len(train) ** (math.pi / 8)) / bs / bs))
        if args.clora_shared:
            # identical training recipe to the bayes branch; only the method-specific parts (contextual nets, KL) differ
            del model, opt, opt2
            torch.cuda.empty_cache()
            base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
            targets = [t for t in args.targets.split(",") if t]
            model = get_peft_model(base, LoraConfig(r=8, lora_alpha=8, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
            clora_lib.convert(model)
            bs = 16 if args.task in ("wg_s", "wg_m", "boolq") else 8
            steps_per_epoch = math.ceil(len(train) / bs)
            total_steps = args.steps or (args.epochs or 10) * steps_per_epoch
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999), eps=1e-5, weight_decay=0.1)
            sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[4 * steps_per_epoch, 6 * steps_per_epoch], gamma=0.1)
            opt2 = sched2 = None
            eval_every = args.eval_every_steps or args.eval_every_epochs * steps_per_epoch
            n_mc_eval = args.n_mc
            label_smoothing, nl_scale = args.label_smoothing, 1.0
            kl_M = max(1, int(100 * (len(train) ** (math.pi / 8)) / bs / bs))

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"method={m} task={args.task} seed={args.seed} train={len(train)} select={len(select)} report={len(report)} "
          f"bs={bs} steps={total_steps} trainable={n_tr/1e6:.2f}M", flush=True)

    rng = random.Random(args.seed)
    step, ep = 0, 0
    best = {"sel_nll": float("inf")}
    best_state = None
    history = []

    def trainable_state():
        # all adapter state: trainable params AND buffers (e.g. the spectral-norm u/v vectors of the Bayesian-LoRA
        # flow, which are updated during training); restoring only the params left stale buffers (bug fixed 17:40)
        trainable = {k for k, v in model.named_parameters() if v.requires_grad}
        return {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable or "lora_" in k}

    def run_eval():
        nonlocal best_state
        sel = evaluate(model, tok, select, target_ids, n_mc_eval, m)
        rec = {"step": step, "select": sel}
        lams = [mod.lamda().item() for mod in model.modules() if mod.__class__.__name__ == "InducingWeight"]
        sds = [mod.inducing_sd().mean().item() for mod in model.modules() if mod.__class__.__name__ == "InducingWeight"]
        if lams:
            rec["lambda_mean"], rec["lambda_max"], rec["inducing_sd_mean"] = sum(lams) / len(lams), max(lams), sum(sds) / len(sds)
            print(f"  [noise step {step}] lambda mean={rec['lambda_mean']:.2e} max={rec['lambda_max']:.2e} inducing_sd mean={rec['inducing_sd_mean']:.2e}", flush=True)
        history.append(rec)
        print(f"  [eval step {step}] select({'MC' if n_mc_eval else 'det'}): acc={sel['acc']:.2f} conf={sel['conf']:.2f} ece={sel['ece']:.2f} nll={sel['nll']:.4f}", flush=True)
        if sel["nll"] < best["sel_nll"]:
            best.update(sel_nll=sel["nll"], step=step)
            best_state = trainable_state()

    model.train()
    t0 = time.time()
    run_ce = run_kl = 0.0
    while step < total_steps:
        for prompts, y in batches(train, bs, True, rng):
            model.train()
            logits = class_logits(model, tok, prompts, target_ids)
            y = y.cuda()
            nll = F.cross_entropy(logits, y, label_smoothing=label_smoothing) * nl_scale
            if m == "bayes":
                kl = model.base_model._get_bayesian_lora_loss()
                loss = nll + kl_coef * kl
                run_kl += kl.item()
            elif m == "monteclora":
                kl = model.base_model._get_monteclora_loss()
                kl = kl if isinstance(kl, torch.Tensor) else torch.zeros((), device="cuda")
                loss = nll + kl
                run_kl += kl.item()
            elif m == "clora":
                i = (step % kl_M) or kl_M
                pi = 2**i / (2 ** (kl_M + 1) - 1)
                kl = clora_lib.kl(model) / 65
                loss = nll + kl * pi * 1e-6
                run_kl += kl.item()
            else:
                loss = nll
            opt.zero_grad(set_to_none=True)
            if opt2:
                opt2.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if opt2:
                opt2.step()
                sched2.step()
            step += 1
            run_ce += nll.item()
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}")
            if step % 50 == 0:
                print(f"step {step}/{total_steps} ce={run_ce/50:.4f} kl={run_kl/50:.3e} lr={opt.param_groups[0]['lr']:.2e} "
                      f"({(time.time()-t0)/step:.2f}s/step)", flush=True)
                run_ce = run_kl = 0.0
            if not args.full_train and (step % eval_every == 0 or step == total_steps):
                run_eval()
            if step >= total_steps:
                break
        ep += 1

    # ---- final reporting
    if args.full_train:
        results = {"args": vars(args), "train_time_s": time.time() - t0, "n_train": len(train)}
        for split_name, data in (("val", report), ("test", test)):
            if not data:
                continue
            results[split_name] = {"det": evaluate(model, tok, data, target_ids, 0, m)}
            if m != "lora":
                results[split_name]["mc"] = evaluate(model, tok, data, target_ids, n_mc_eval, m)
            print(f"REPORT {split_name} (final ckpt, n={len(data)}):", json.dumps(results[split_name]), flush=True)
        results["total_time_s"] = time.time() - t_start
        results["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
        if args.checks and m == "bayes":
            results["checks"] = integration_checks(model, tok, report, target_ids, args)
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=1)
        return
    results = {"args": vars(args), "best_step": best["step"], "history": history, "train_time_s": time.time() - t0}
    results["final"] = {"det": evaluate(model, tok, report, target_ids, 0, m)}
    if m != "lora":
        results["final"]["mc"] = evaluate(model, tok, report, target_ids, n_mc_eval, m)
    with torch.no_grad():
        missing, unexpected = model.load_state_dict(best_state, strict=False)
        assert not unexpected, unexpected
    results["best"] = {"det": evaluate(model, tok, report, target_ids, 0, m)}
    if m != "lora":
        results["best"]["mc"] = evaluate(model, tok, report, target_ids, n_mc_eval, m)
    if test:  # official test split, early-stopped (best hold-out NLL) checkpoint
        results["test_best"] = {"det": evaluate(model, tok, test, target_ids, 0, m)}
        if m != "lora":
            results["test_best"]["mc"] = evaluate(model, tok, test, target_ids, n_mc_eval, m)
        print("REPORT test best-ckpt:", json.dumps(results["test_best"]), flush=True)
    print("REPORT best-ckpt:", json.dumps(results["best"]), flush=True)
    print("REPORT final-ckpt:", json.dumps(results["final"]), flush=True)

    if args.checks and m == "bayes":
        results["checks"] = integration_checks(model, tok, report, target_ids, args)
    results["total_time_s"] = time.time() - t_start
    results["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
    print(f"peak GPU memory {results['peak_gpu_gb']:.1f} GB, total time {results['total_time_s']/60:.1f} min", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


@torch.no_grad()
def integration_checks(model, tok, report, target_ids, args):
    """PEFT integration checks on the trained Llama-2 adapter."""
    import copy
    import tempfile

    model.eval()
    probe = [p for p, _ in report[:16]]
    ref = class_logits(model, tok, probe, target_ids)
    res = {}
    res["eval_deterministic"] = bool(torch.equal(class_logits(model, tok, probe, target_ids), ref))
    with enable_probabilistic_sampling(model):
        s1 = class_logits(model, tok, probe, target_ids)
        s2 = class_logits(model, tok, probe, target_ids)
    res["samples_differ"] = bool(not torch.equal(s1, s2))
    res["sample_spread"] = (s1 - s2).abs().max().item()
    res["back_to_deterministic"] = bool(torch.equal(class_logits(model, tok, probe, target_ids), ref))
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        files = os.listdir(tmp)
        fresh = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
        loaded = PeftModel.from_pretrained(fresh, tmp).eval()
        res["save_load_maxdiff"] = (class_logits(loaded, tok, probe, target_ids) - ref).abs().max().item()
        res["adapter_files"] = files
        del loaded, fresh
    torch.cuda.empty_cache()
    merged = model.merge_and_unload()  # last step: modifies the model
    out = class_logits(merged, tok, probe, target_ids)
    res["merge_maxdiff"] = (out - ref).abs().max().item()
    res["merge_argmax_agree"] = (out.argmax(1) == ref.argmax(1)).float().mean().item()
    res["logit_scale"] = ref.abs().max().item()
    print("CHECKS:", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    main()
