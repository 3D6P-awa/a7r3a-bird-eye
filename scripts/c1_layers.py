#!/usr/bin/env python3
"""Copy of Stage74Torch.forward that exposes every intermediate layer (PC-only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

C1 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C1 / "scripts"))
import stage74_torch as st  # noqa: E402


def forward_layers(model: st.Stage74Torch, x64: torch.Tensor) -> dict[str, torch.Tensor]:
    if x64.dtype != torch.float64:
        x64 = x64.to(torch.float64)
    h0 = st.conv_exact(x64, model._w(0, 0), model._b(0, 3, 6), st.OP_QUANT[(0, 0)], stride=1)
    h0 = st.conv_exact(h0, model._w(0, 4), model._b(0, 5, 12), st.OP_QUANT[(0, 4)], stride=2)
    h0 = st.conv_exact(h0, model._w(0, 1), model._b(0, 2, 12), st.OP_QUANT[(0, 1)], stride=1)
    x32 = st.avgpool2x2_exact(x64)
    h1 = st.conv_exact(x32, model._w(1, 0), model._b(1, 1, 6), st.OP_QUANT[(1, 0)])
    h1 = st.conv_exact(h1, model._w(1, 2), model._b(1, 3, 12), st.OP_QUANT[(1, 2)])
    c24 = torch.cat([h0, h1], dim=1)
    h3 = st.conv_exact(c24, model._w_strip(3, 0, 24).reshape(model._w(3, 0).shape[0], 24, 1, 1),
                       model._b(3, 5, 12), st.OP_QUANT[(3, 0)])
    h3 = st.conv_exact(h3, model._w(3, 6), model._b(3, 7, 30), st.OP_QUANT[(3, 6)], pad=1)
    h3 = st.se_exact(h3, model._w_strip(3, 1, 30), model._w_strip(3, 2, 10), "N3")
    h3 = st.conv_exact(h3, model._w_strip(3, 3, 30).reshape(model._w(3, 3).shape[0], 30, 1, 1),
                       model._b(3, 4, 12), st.OP_QUANT[(3, 3)])
    h4 = st.conv_exact(h3, model._w(4, 0), model._b(4, 1, 30), st.OP_QUANT[(4, 0)], pad=1)
    h4_14 = st.se_exact(h4, model._w_strip(4, 2, 30), model._w_strip(4, 3, 10), "N4", pool2x2=True)
    h2 = st.conv_exact(st.avgpool2x2_exact(c24), model._w_strip(2, 0, 24).reshape(model._w(2, 0).shape[0], 24, 1, 1),
                       model._b(2, 1, 12), st.OP_QUANT[(2, 0)])
    h2 = st.conv_exact(h2, model._w(2, 2), model._b(2, 3, 12), st.OP_QUANT[(2, 2)], pad=1, groups=12)
    f42 = torch.cat([h4_14, h2], dim=1)
    b18 = st.conv_exact(st.avgpool2x2_exact(f42),
                        model._w_strip(5, 14, 42).reshape(model._w(5, 14).shape[0], 42, 1, 1),
                        model._b(5, 15, 18), st.OP_QUANT[(5, 14)])
    a = st.conv_exact(f42, model._w_strip(5, 0, 42).reshape(model._w(5, 0).shape[0], 42, 1, 1),
                      model._b(5, 13, 42), st.OP_QUANT[(5, 0)])
    a = st.conv_exact(a, model._w(5, 1), model._b(5, 2, 42), st.OP_QUANT[(5, 1)], pad=1, groups=42)
    a = st.se_exact(a, model._w_strip(5, 5, 42), model._w_strip(5, 6, 14), "N5-A")
    b = st.conv_exact(a, model._w_strip(5, 7, 42).reshape(model._w(5, 7).shape[0], 42, 1, 1),
                      model._b(5, 8, 42), st.OP_QUANT[(5, 7)])
    b = st.conv_exact(b, model._w(5, 9), model._b(5, 10, 42), st.OP_QUANT[(5, 9)], pad=1, groups=42)
    y42 = st.se_exact(b, model._w_strip(5, 11, 42), model._w_strip(5, 12, 14), "N5-B", pool2x2=True)
    y18 = st.conv_exact(b18, model._w(5, 3), model._b(5, 4, 18), st.OP_QUANT[(5, 3)],
                        pad=1, groups=18, minus=True)
    f60 = torch.cat([y42, y18], dim=1)
    branches = []
    for wi1, bi1, wi5, bi5 in ((0, 16, 7, 8), (27, 37, 9, 10), (1, 2, 11, 12), (3, 4, 13, 14), (5, 6, 15, 17)):
        h = st.conv_exact(f60, model._w_strip(6, wi1, 60).reshape(model._w(6, wi1).shape[0], 60, 1, 1),
                          model._b(6, bi1, 12), st.OP_QUANT[(6, wi1)])
        branches.append(st.conv_exact(h, model._w(6, wi5), model._b(6, bi5, 30), st.OP_QUANT[(6, wi5)]))
    feat_pre = torch.cat(branches, dim=1)
    feat_se = st.se_exact(feat_pre, model._w_strip(6, 18, 150), model._w_strip(6, 19, 15), "N6")
    w20 = model._w_strip(6, 20, 1350)
    b21 = model._b(6, 21, 100)
    acc20 = feat_se.reshape(feat_se.shape[0], -1) @ w20.t() + b21 * float(st.OP_QUANT[(6, 20)].bias_mul)
    hidden = st.fixed_epilogue_ste(acc20, st.OP_QUANT[(6, 20)])
    acc29 = hidden @ model._w(6, 29).t() + model._b(6, 30, 1) * float(1 << 6)
    score = st.sony_sigmoid_f32(acc29.detach().to(torch.float32) * float(np.float32(1.0 / 262144.0))).to(torch.float64)
    return {
        "x64": x64, "n0": h0, "n1": h1, "c24": c24, "n2": h2, "n3": h3, "n4": h4, "h4_14": h4_14,
        "f42": f42, "b18": b18, "n5_a": a, "n5_b": b, "y42": y42, "y18": y18, "f60": f60,
        "n6_branches": torch.cat(branches, dim=1), "feat_pre": feat_pre, "feat_se": feat_se,
        "hidden100": hidden, "score_acc29": acc29, "score_hard": score,
    }
