"""
C-LoRA (Rahmati et al., NeurIPS 2025) ported onto PEFT LoRA Linear layers.

Follows the official implementation (github.com/ahra99/c_lora, modelwrappers/c_lora.py, bayes_eps=0.05,
bayes_beta=0.2) line by line:
  - per layer a contextual net  z = A x (r) -> Linear(r, 64) -> ReLU -> Linear(64, 2 r^2) = [E_m, E_g]
  - mean path   : out += B (E_m(x) z) * scaling                          (always)
  - noise path  : sigma = sigmoid(E_g)^2, flipout signs r_E, s_E          (only when sampling)
                  out += B (s_E * ((sigma * eps) (z * r_E))) * scaling
  - KL          : sum over tokens/entries of KL(N(E_m, sigma) || N(0, beta=0.2))
In training the noise path is on (blobsample=True); at eval M=0 uses the mean path only, M>0 samples.
"""

import contextlib
import math
import types

import torch
import torch.nn.functional as F
from torch import nn

from peft.tuners.lora.layer import Linear as LoraLinear

BAYES_BETA = 0.2


class ContextualE(nn.Module):
    def __init__(self, r, hidden=64):
        super().__init__()
        self.e1 = nn.Linear(r, hidden)
        self.e2 = nn.Linear(hidden, 2 * r * r)

    def forward(self, x):
        return self.e2(F.relu(self.e1(x)))


def _forward(self, x, *args, **kwargs):
    result = self.base_layer(x, *args, **kwargs)
    if self.disable_adapters or self.merged:
        return result
    prev = result.dtype
    for name in self.active_adapters:
        if name not in self.lora_A:
            continue
        A, B, ctx = self.lora_A[name], self.lora_B[name], self.lora_ctx[name]
        r, scaling = self.r[name], self.scaling[name]
        xa = self.lora_dropout[name](x.to(A.weight.dtype))
        z = A(xa)  # (b, t, r)
        E = ctx(z)
        Em, Eg = E[..., : r * r], torch.sigmoid(E[..., r * r :])  # bayes_eps in (0,1) -> sigmoid
        self._E_m, self._E_g = Em, Eg
        Emm = Em.reshape(*Em.shape[:-1], r, r)
        result = result + (B(torch.matmul(Emm, z.unsqueeze(-1)).squeeze(-1)) * scaling).to(prev)
        if self.clora_sample:
            sigma = Eg**2
            r_E = torch.empty_like(z).uniform_(-1, 1).sign()
            s_E = torch.empty_like(z).uniform_(-1, 1).sign()
            noise_E = (sigma * torch.randn_like(Eg)).reshape(*Eg.shape[:-1], r, r)
            my_noise = torch.matmul(noise_E, (z * r_E).unsqueeze(-1)).squeeze(-1)
            result = result + (F.linear(my_noise * s_E, B.weight) * scaling).to(prev)
    return result


def _kl(self):
    sigma = self._E_g.double() ** 2
    mu = self._E_m.double()
    eps = 1e-6
    kl = math.log(BAYES_BETA + eps) - torch.log(sigma + eps) + (sigma**2 + mu**2) / (2 * BAYES_BETA**2 + eps) - 0.5
    return kl.sum()


def _layers(model):
    return [m for m in model.modules() if isinstance(m, LoraLinear) and hasattr(m, "lora_ctx")]


def convert(model):
    n = 0
    for m in list(model.modules()):
        if isinstance(m, LoraLinear):
            m.lora_ctx = nn.ModuleDict()
            for name in m.lora_A:
                A = m.lora_A[name].weight
                m.lora_ctx[name] = ContextualE(m.r[name]).to(device=A.device, dtype=A.dtype)
            m.clora_sample_eval = False
            m.forward = types.MethodType(_forward, m)
            m.clora_kl = types.MethodType(_kl, m)
            n += 1
    # sample in training mode, mean path in eval mode unless sampling() is active
    for m in _layers(model):
        type(m).clora_sample = property(lambda self: self.training or getattr(self, "clora_sample_eval", False))
    assert n > 0
    return n


def ctx_params(model):
    return [p for m in _layers(model) for p in m.lora_ctx.parameters()]


def kl(model):
    return sum(m.clora_kl() for m in _layers(model)).float()


@contextlib.contextmanager
def sampling(model):
    layers = _layers(model)
    for m in layers:
        m.clora_sample_eval = True
    try:
        yield
    finally:
        for m in layers:
            m.clora_sample_eval = False
