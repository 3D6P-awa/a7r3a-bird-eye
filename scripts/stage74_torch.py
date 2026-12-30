#!/usr/bin/env python3
"""PyTorch Stage74-equivalent fixed-point forward for A7R3 sa_aed.bin.

This is a clean-room rebuild of the frozen Stage74 PC reference model
(E:/Agent/backbone_work/sa_aed_pc_model_stage74.py), keeping the exact
N0..N6 operator graph, fixed-point quantization constants, weight layout,
rounding and saturation semantics.  It supports:
  * exact_inference: integer-valued float64 simulation (bit-exact vs Stage74
    for the 13 supported test config avg2/manifest9/minus/floor);
  * QAT training: normalized float32 parameters -> STE int16 weight
    fake-quantization; STE through fixed-point shifts / leaky / SE quantization.

Only PC/offline.  Never connects to or writes the camera / Flash.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"E:\Agent")
WEIGHTS_DIR = Path(os.environ.get(
    "A7R3A_FACTORY_WEIGHTS",
    str(ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"),
))
OUT_DIR = ROOT / "backbone_work" / "bird_eye_train_20261229"


@dataclass(frozen=True)
class OpQuant:
    q: int
    bias_mul: int
    coeff: int
    shift: int


OP_QUANT: dict[tuple[int, int], OpQuant] = {
    (0, 0): OpQuant(15, 0x1000, 0xA3D7, 22),
    (0, 4): OpQuant(13, 0x0100, 0xA3D7, 22),
    (0, 1): OpQuant(12, 0x0080, 0xA3D7, 22),
    (1, 0): OpQuant(15, 0x1000, 0xA3D7, 22),
    (1, 2): OpQuant(14, 0x0200, 0xA3D7, 22),
    (2, 0): OpQuant(10, 0x0080, 1, 0),
    (2, 2): OpQuant(13, 0x0400, 0xA3D7, 22),
    (3, 0): OpQuant(12, 0x0200, 1, 0),
    (3, 6): OpQuant(12, 0x0200, 0xA3D7, 22),
    (3, 3): OpQuant(12, 0x0400, 1, 0),
    (4, 0): OpQuant(13, 0x0400, 0xA3D7, 22),
    (5, 14): OpQuant(11, 0x0200, 1, 0),
    (5, 0): OpQuant(12, 0x0400, 1, 0),
    (5, 1): OpQuant(13, 0x0800, 0xA3D7, 22),
    (5, 7): OpQuant(12, 0x0100, 1, 0),
    (5, 9): OpQuant(12, 0x0800, 0xA3D7, 22),
    (5, 3): OpQuant(13, 0x1000, 0xA3D7, 22),
    (6, 0): OpQuant(11, 0x0100, 0x999A, 17),
    (6, 1): OpQuant(11, 0x0100, 0x999A, 17),
    (6, 3): OpQuant(11, 0x0100, 0x999A, 17),
    (6, 5): OpQuant(11, 0x0100, 0x999A, 17),
    (6, 27): OpQuant(11, 0x0100, 0x999A, 17),
    (6, 7): OpQuant(10, 0x0100, 0x999A, 17),
    (6, 9): OpQuant(10, 0x0100, 0x999A, 17),
    (6, 11): OpQuant(10, 0x0100, 0x999A, 17),
    (6, 13): OpQuant(10, 0x0100, 0x999A, 17),
    (6, 15): OpQuant(10, 0x0100, 0x999A, 17),
    (6, 20): OpQuant(11, 0x0100, 0xA3D7, 22),
    (7, 12): OpQuant(14, 0x0800, 0xA3D7, 22),
    (7, 14): OpQuant(15, 0x0200, 0xA3D7, 22),
    (7, 2): OpQuant(10, 0x0040, 0xA3D7, 22),
    (7, 4): OpQuant(16, 0x0100, 0xA3D7, 22),
    (7, 6): OpQuant(9, 0x0020, 0xA3D7, 22),
}


@dataclass(frozen=True)
class SeQuant:
    fc1_q: int
    sig_in_scale: float
    sig_clamp_max: float
    sig_out_scale: float
    rescale_q: int
    gap_mul: int = 0
    gap_shift: int = 0
    gap_neg_bias_for_pos: bool = False


SE_QUANT: dict[str, SeQuant] = {
    "N3": SeQuant(11, 2.0**-22, 65535.0 / 65536.0, 16384.0, 12, 42, 13, True),
    "N4": SeQuant(13, 2.0**-21, 65535.0 / 65536.0, 65536.0, 14, 42, 11, True),
    "N5-A": SeQuant(12, 2.0**-21, 65535.0 / 65536.0, 65536.0, 15, 334, 14, True),
    "N5-B": SeQuant(11, 2.0**-23, 65535.0 / 65536.0, 65536.0, 15, 334, 14, True),
    "N6": SeQuant(12, 2.0**-22, 65535.0 / 524288.0, 524288.0, 12, 0x0E39, 14, False),
}

def _f32_from_bits(bits: int) -> float:
    return float(np.frombuffer(np.uint32(bits).tobytes(), dtype="<f4")[0])


# Stage74 sony_exp float32 constants, bit-exact.
_LOG2E = _f32_from_bits(0x3FB8AA3B)
_LN2 = _f32_from_bits(0x3F317218)
_C5 = _f32_from_bits(0x3C5757D6)
_C4 = _f32_from_bits(0x3D1647E3)
_C3 = _f32_from_bits(0x3E2CC9E4)
_C2 = _f32_from_bits(0x3EFFD95A)


def sony_exp_f32(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.float32)
    log2e = torch.tensor(_LOG2E, dtype=torch.float32, device=x.device)
    ln2 = torch.tensor(_LN2, dtype=torch.float32, device=x.device)
    half = torch.tensor(0.5, dtype=torch.float32, device=x.device)
    xc = torch.clamp(x, -30.0, 30.0)
    k = torch.floor(xc * log2e + half)
    r = xc - k * ln2
    p = torch.tensor(_C5, dtype=torch.float32, device=x.device)
    p = p * r + torch.tensor(_C4, dtype=torch.float32, device=x.device)
    p = p * r + torch.tensor(_C3, dtype=torch.float32, device=x.device)
    p = p * r + torch.tensor(_C2, dtype=torch.float32, device=x.device)
    p = p * r + torch.tensor(1.0, dtype=torch.float32, device=x.device)
    p = p * r + torch.tensor(1.0, dtype=torch.float32, device=x.device)
    return p * torch.exp2(k)


def sony_sigmoid_f32(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.float32)
    one = torch.tensor(1.0, dtype=torch.float32, device=x.device)
    return one / (one + sony_exp_f32(-x))


def _scalar_like(x: torch.Tensor, value: float) -> torch.Tensor:
    return torch.tensor(float(value), dtype=x.dtype, device=x.device)


def ste_round(x: torch.Tensor) -> torch.Tensor:
    """Round half-to-even with zero-gradient-free STE identity."""
    return x + (torch.round(x.detach()) - x).detach()


def fake_quant_int16_norm(param: torch.Tensor) -> torch.Tensor:
    """Normalized parameter (value/4096) -> exact integer code float64 via STE."""
    w = param.to(torch.float64) * 4096.0
    wh = torch.clamp(torch.round(w.detach()), -32768.0, 32767.0)
    return w + (wh - w).detach()


def freeze_tensor(arr: np.ndarray, dtype=torch.float64) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype)


def fixed_epilogue_ste(acc: torch.Tensor, oq: OpQuant, *, minus: bool = False) -> torch.Tensor:
    """Exact ZIMA SA5 PE epilogue + STE for shifts/leaky rounding, in float64."""
    q = oq.q
    if q > 0:
        rb = _scalar_like(acc, 1 << (q - 1))
        if minus:
            adj = torch.where(acc < 0, acc + rb, acc - rb)
        else:
            adj = torch.where(acc >= 0, acc + rb, acc - rb)
        lo = _scalar_like(acc, -(32768 << q))
        hi = _scalar_like(acc, 32767 << q)
        adj = torch.clamp(adj, lo, hi)
        denom = _scalar_like(acc, float(1 << q))
        xf = adj / denom
        xh = torch.floor(xf.detach())
        x = xf + (xh - xf).detach()
    else:
        x = acc
    if oq.shift > 0:
        slope = float(oq.coeff) / float(1 << oq.shift)
        xd = x.detach()
        xf = torch.where(x >= 0, x, x * slope)
        neg_num = xd * float(oq.coeff) + float(1 << (oq.shift - 1))
        neg_hard = torch.floor(neg_num / float(1 << oq.shift))
        hard = torch.where(xd >= 0, xd, neg_hard)
        x = xf + (hard - xf).detach()
    lo16 = _scalar_like(x, -32768.0)
    hi16 = _scalar_like(x, 32767.0)
    # Use STE-compatible hard clamp: forward exact clip, gradient zero outside.
    return torch.clamp(x, lo16, hi16)


def conv_exact(
    x: torch.Tensor,
    wq: torch.Tensor,
    bq: torch.Tensor | None,
    oq: OpQuant,
    *,
    stride: int = 1,
    pad: int = 0,
    groups: int = 1,
    minus: bool = False,
) -> torch.Tensor:
    """Exact integer convolution in float64 + fixed epilogue."""
    acc = F.conv2d(x, wq, None, stride=stride, padding=pad, groups=groups)
    if bq is not None:
        acc = acc + (bq * float(oq.bias_mul)).view(1, -1, 1, 1)
    return fixed_epilogue_ste(acc, oq, minus=minus)


def avgpool2x2_exact(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    s = x.reshape(b, c, h // 2, 2, w // 2, 2).sum(dim=(3, 5))
    xf = s / 4.0
    xh = torch.floor(xf.detach())
    return xf + (xh - xf).detach()


def maxpool2x2_exact(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 2, 2, w // 2, 2).amax(dim=(3, 5))


def se_exact(
    x: torch.Tensor,
    w_fc1: torch.Tensor,
    w_fc2: torch.Tensor,
    key: str,
    *,
    pool2x2: bool = False,
) -> torch.Tensor:
    """Fixed SE gate matching Stage74 apply_se_and_optional_pool fixed mode."""
    sq = SE_QUANT[key]
    b, c, h, w = x.shape
    xd = x.detach()
    if sq.gap_mul:
        s = xd.sum(dim=(2, 3))
        gp = s * float(sq.gap_mul)
        rg = float(1 << (sq.gap_shift - 1))
        if sq.gap_neg_bias_for_pos:
            gpr = torch.where(s < 0, gp + rg, gp - rg)
        else:
            gpr = torch.where(s >= 0, gp + rg, gp - rg)
        gpr = torch.clamp(gpr, float(-(32768 << sq.gap_shift)), float(32767 << sq.gap_shift))
        gap_hard = torch.floor(gpr / float(1 << sq.gap_shift))
        gap_float = x.mean(dim=(2, 3)) * (h * w * sq.gap_mul / float(1 << sq.gap_shift))
        gap = gap_float + (gap_hard - gap_float).detach()
    else:
        gap_hard = torch.round(xd.mean(dim=(2, 3)))
        gap_float = x.mean(dim=(2, 3))
        gap = gap_float + (gap_hard - gap_float).detach()
    # FC1 exact int matmul with ReLU + shift.
    acc1 = gap @ w_fc1.t()
    r1 = float(1 << (sq.fc1_q - 1))
    x1d = torch.relu(acc1.detach())
    s1_hard = torch.clamp(x1d + r1, 0.0, float(32767 << sq.fc1_q))
    s1_hard = torch.floor(s1_hard / float(1 << sq.fc1_q))
    s1_float = torch.relu(acc1) / float(1 << sq.fc1_q)
    s1 = s1_float + (s1_hard - s1_float).detach()
    # FC2 + Stage74 float32 sigmoid path.
    acc2 = s1 @ w_fc2.t()
    acc2d = acc2.detach()
    z_f32 = (acc2d * float(sq.sig_in_scale)).to(torch.float32)
    sig_hard = sony_sigmoid_f32(z_f32).to(torch.float64)
    sig_c = torch.clamp(sig_hard, 0.0, float(sq.sig_clamp_max))
    u16 = torch.clamp(torch.trunc(sig_c * float(sq.sig_out_scale)), 0.0, 65535.0)
    # Rescale exact integer.
    p = xd * u16.view(b, c, 1, 1)
    rq = float(1 << (sq.rescale_q - 1))
    pr = torch.where(p < 0, p + rq, p - rq)
    pr = torch.clamp(pr, float(-(32768 << sq.rescale_q)), float(32767 << sq.rescale_q))
    y_hard = torch.floor(pr / float(1 << sq.rescale_q))
    y_hard = torch.clamp(y_hard, -32768.0, 32767.0)
    # STE smooth proxy.
    sig_proxy = torch.sigmoid(acc2 * float(sq.sig_in_scale))
    sig_proxy = torch.clamp(sig_proxy, 0.0, float(sq.sig_clamp_max))
    y_float = x * (sig_proxy.view(b, c, 1, 1) * float(sq.sig_out_scale) / float(1 << sq.rescale_q))
    y = y_float + (y_hard - y_float).detach()
    y = torch.clamp(y, -32768.0, 32767.0)
    return maxpool2x2_exact(y) if pool2x2 else y


def head_int_exact(acc: torch.Tensor, out_shift: int) -> torch.Tensor:
    """Stage74 integer_head_from_s: asym +/- rounding, clip and shift, with STE."""
    xd = acc.detach()
    rb = float(1 << (out_shift - 1))
    adj = torch.where(xd >= 0, xd + rb, xd - rb)
    adj = torch.clamp(adj, float(-(32768 << out_shift)), float((32767 << out_shift) - 1))
    hard = torch.floor(adj / float(1 << out_shift))
    hard = torch.clamp(hard, -32768.0, 32767.0)
    xf = acc / float(1 << out_shift)
    return xf + (hard - xf).detach()


def warp_roi_corner_u8_torch(roi: torch.Tensor, *, out_h: int = 64, out_w: int = 64, gain: int = 128) -> torch.Tensor:
    """Hardware corner bilinear warp on a uint8 ROI tensor; returns float64 int codes."""
    a = roi.to(torch.float64)
    h, w = a.shape
    ys = torch.arange(out_h, dtype=torch.float64, device=a.device) * (h / out_h)
    xs = torch.arange(out_w, dtype=torch.float64, device=a.device) * (w / out_w)
    y0 = torch.floor(ys).to(torch.int64)
    x0 = torch.floor(xs).to(torch.int64)
    y1 = torch.clamp(y0 + 1, max=h - 1)
    x1 = torch.clamp(x0 + 1, max=w - 1)
    wy = (ys - y0.to(torch.float64))[:, None]
    wx = (xs - x0.to(torch.float64))[None, :]
    top = a[y0[:, None], x0[None, :]] * (1.0 - wx) + a[y0[:, None], x1[None, :]] * wx
    bot = a[y1[:, None], x0[None, :]] * (1.0 - wx) + a[y1[:, None], x1[None, :]] * wx
    q = (top * (1.0 - wy) + bot * wy) * float(gain)
    v = torch.floor(q + 1e-9)
    return torch.clamp(v, 0.0, 32767.0).unsqueeze(0)


def load_stage74_op_arrays(weights_dir: Path = WEIGHTS_DIR) -> tuple[dict, dict[int, list[dict]], list[list[torch.Tensor]]]:
    manifest = json.loads((Path(weights_dir) / "manifest.json").read_text(encoding="utf-8"))
    stage_ops: dict[int, list[dict]] = {}
    tensors: list[list[torch.Tensor]] = []
    for st in manifest["stages"]:
        ni = int(st["nested_index"])
        ops = st["ops"]
        stage_ops[ni] = ops
        stage_arrs = []
        for oi, op in enumerate(ops):
            arr = np.frombuffer((Path(weights_dir) / op["file"]).read_bytes(), dtype="<i2").copy()
            d0, d1, d2, d3 = op["dims"]
            if d1 == 0 and d2 == 0 and d3 == 0:
                out = arr[:d0]
            elif d2 == 0 and d3 == 0:
                out = arr.reshape(d1, d0)
            elif d0 == 1 and d1 == 1:
                out = arr.reshape(d3, d2)
            else:
                kw_pad, kh, cin, cout = d0, d1, d2, d3
                kw_real = 3 if kw_pad == 4 else (5 if kw_pad == 8 else kw_pad)
                out = arr.reshape(cout, cin, kh, kw_pad)[:, :, :, :kw_real]
            if ni == 6 and oi == 20:
                # N6 conv3 / FC1350->100: storage has 2 padded input columns per row.
                out = out[:, :1350]
            stage_arrs.append(out.copy())
        tensors.append(stage_arrs)
    return manifest, stage_ops, tensors


def infer_real_shape_and_load(op: dict, weights_dir: Path = WEIGHTS_DIR) -> np.ndarray:
    """Standalone helper copied for compatibility with Stage74 layout."""
    arr = np.frombuffer((Path(weights_dir) / op["file"]).read_bytes(), dtype="<i2").copy()
    d0, d1, d2, d3 = op["dims"]
    if d1 == 0 and d2 == 0 and d3 == 0:
        out = arr[:d0]
    elif d2 == 0 and d3 == 0:
        out = arr.reshape(d1, d0)
    elif d0 == 1 and d1 == 1:
        out = arr.reshape(d3, d2)
    else:
        kw_pad, kh, cin, cout = d0, d1, d2, d3
        kw_real = 3 if kw_pad == 4 else (5 if kw_pad == 8 else kw_pad)
        out = arr.reshape(cout, cin, kh, kw_pad)[:, :, :, :kw_real]
    return out.copy()


# Map layout tensor names -> (stage, op_index, canonical transform)
# conv5_bk.weight -> N6 op pair, canonical [30,12,5,5]; bias -> [30] (padded 32 in storage)
# conv3.weight -> N6 op20 canonical [100,1350]; bias -> op21 [100]
# head matrix/bias -> N6 op index.
LAYOUT_TO_OP: dict[str, int] = {
    "conv5_b0.weight": 7, "conv5_b0.bias": 8,
    "conv5_b1.weight": 9, "conv5_b1.bias": 10,
    "conv5_b2.weight": 11, "conv5_b2.bias": 12,
    "conv5_b3.weight": 13, "conv5_b3.bias": 14,
    "conv5_b4.weight": 15, "conv5_b4.bias": 17,
    "conv3.weight": 20, "conv3.bias": 21,
    "r22.weight": 22, "r23.bias": 23,
    "r24.weight": 24, "r25.bias": 25,
    "r26.weight": 26, "r28.bias": 28,
    "r29.weight": 29, "r30.bias": 30,
    "r31.weight": 31, "r32.bias": 32,
    "r33.weight": 33, "r34.bias": 34,
    "r35.weight": 35, "r36.bias": 36,
}

# Remove accidental extra key in placeholder set by rebuilding explicitly.
TRAINABLE_RECORDS_26 = set(LAYOUT_TO_OP.keys())


class Stage74Torch(nn.Module):
    """Stage74 fixed-point graph; supports all-params frozen, N6 26 trainable, or all trainable."""

    def __init__(self, weights_dir: Path = WEIGHTS_DIR, *, trainable: str = "n6_26", device: str | torch.device = "cpu"):
        super().__init__()
        self.weights_dir = Path(weights_dir)
        self.trainable_mode = trainable
        self.device_ = torch.device(device)
        manifest, stage_ops, tensors = load_stage74_op_arrays(self.weights_dir)
        self.manifest = manifest
        self.stage_ops = stage_ops
        self._stage_tensors = tensors
        self.trainable_ops: set[tuple[int, int]] = set()
        if trainable == "n6_26":
            self.trainable_ops = {(6, op_idx) for op_idx in LAYOUT_TO_OP.values()}
        elif trainable == "all":
            for ni in range(7):
                for oi in range(len(tensors[ni])):
                    self.trainable_ops.add((ni, oi))
        elif trainable == "all95":
            for ni in range(8):
                for oi in range(len(tensors[ni])):
                    self.trainable_ops.add((ni, oi))
        elif trainable != "none":
            raise ValueError(f"unknown trainable mode {trainable!r}")
        self.param_refs: dict[tuple[int, int], nn.Parameter] = {}
        self.frozen_refs: dict[tuple[int, int], torch.Tensor] = {}
        for ni in range(7):
            for oi, arr in enumerate(tensors[ni]):
                key = (ni, oi)
                if key in self.trainable_ops:
                    p = nn.Parameter(torch.as_tensor(arr.astype(np.float32) / 4096.0, dtype=torch.float32))
                    self.register_parameter(f"w_{ni}_{oi}", p)
                    self.param_refs[key] = p
                else:
                    self.register_buffer(f"f_{ni}_{oi}", torch.as_tensor(arr, dtype=torch.float64))
                    self.frozen_refs[key] = getattr(self, f"f_{ni}_{oi}")
        self.to(self.device_)

    def _w(self, ni: int, oi: int) -> torch.Tensor:
        key = (ni, oi)
        if key in self.param_refs:
            return fake_quant_int16_norm(self.param_refs[key])
        return getattr(self, f"f_{ni}_{oi}")

    def _b(self, ni: int, oi: int, n: int | None = None) -> torch.Tensor:
        w = self._w(ni, oi)
        return w[:n] if n is not None else w

    def _w_strip(self, ni: int, oi: int, c_real: int) -> torch.Tensor:
        return self._w(ni, oi)[:, :c_real]

    def _pair_conv5(self, x: torch.Tensor, wi: int, bi: int, qkey: tuple[int, int]) -> torch.Tensor:
        return conv_exact(x, self._w(6, wi), self._b(6, bi, 30), OP_QUANT[qkey])

    def forward(self, x64: torch.Tensor, return_details: bool = False) -> dict:
        """x64: [B,1,64,64] integer-valued float64/float32 codes (pixel<<7)."""
        if x64.dtype != torch.float64:
            x64 = x64.to(torch.float64)
        # ---------------- N0 ----------------
        h0 = conv_exact(x64, self._w(0, 0), self._b(0, 3, 6), OP_QUANT[(0, 0)], stride=1)
        h0 = conv_exact(h0, self._w(0, 4), self._b(0, 5, 12), OP_QUANT[(0, 4)], stride=2)
        h0 = conv_exact(h0, self._w(0, 1), self._b(0, 2, 12), OP_QUANT[(0, 1)], stride=1)
        # ---------------- N1 (x32 = avg2 floor) ----------------
        x32 = avgpool2x2_exact(x64)
        h1 = conv_exact(x32, self._w(1, 0), self._b(1, 1, 6), OP_QUANT[(1, 0)])
        h1 = conv_exact(h1, self._w(1, 2), self._b(1, 3, 12), OP_QUANT[(1, 2)])
        c24 = torch.cat([h0, h1], dim=1)
        # ---------------- N3 ----------------
        h3 = conv_exact(c24, self._w_strip(3, 0, 24).reshape(self._w(3, 0).shape[0], 24, 1, 1),
                        self._b(3, 5, 12), OP_QUANT[(3, 0)])
        h3 = conv_exact(h3, self._w(3, 6), self._b(3, 7, 30), OP_QUANT[(3, 6)], pad=1)
        h3 = se_exact(h3, self._w_strip(3, 1, 30), self._w_strip(3, 2, 10), "N3")
        h3 = conv_exact(h3, self._w_strip(3, 3, 30).reshape(self._w(3, 3).shape[0], 30, 1, 1),
                        self._b(3, 4, 12), OP_QUANT[(3, 3)])
        # ---------------- N4 ----------------
        h4 = conv_exact(h3, self._w(4, 0), self._b(4, 1, 30), OP_QUANT[(4, 0)], pad=1)
        h4_14 = se_exact(h4, self._w_strip(4, 2, 30), self._w_strip(4, 3, 10), "N4", pool2x2=True)
        # ---------------- N2 ----------------
        h2 = conv_exact(avgpool2x2_exact(c24), self._w_strip(2, 0, 24).reshape(self._w(2, 0).shape[0], 24, 1, 1),
                        self._b(2, 1, 12), OP_QUANT[(2, 0)])
        h2 = conv_exact(h2, self._w(2, 2), self._b(2, 3, 12), OP_QUANT[(2, 2)], pad=1, groups=12)
        f42 = torch.cat([h4_14, h2], dim=1)
        # ---------------- N5 / S6 ----------------
        b18 = conv_exact(avgpool2x2_exact(f42), self._w_strip(5, 14, 42).reshape(self._w(5, 14).shape[0], 42, 1, 1),
                         self._b(5, 15, 18), OP_QUANT[(5, 14)])
        a = conv_exact(f42, self._w_strip(5, 0, 42).reshape(self._w(5, 0).shape[0], 42, 1, 1),
                       self._b(5, 13, 42), OP_QUANT[(5, 0)])
        a = conv_exact(a, self._w(5, 1), self._b(5, 2, 42), OP_QUANT[(5, 1)], pad=1, groups=42)
        a = se_exact(a, self._w_strip(5, 5, 42), self._w_strip(5, 6, 14), "N5-A")
        b = conv_exact(a, self._w_strip(5, 7, 42).reshape(self._w(5, 7).shape[0], 42, 1, 1),
                       self._b(5, 8, 42), OP_QUANT[(5, 7)])
        b = conv_exact(b, self._w(5, 9), self._b(5, 10, 42), OP_QUANT[(5, 9)], pad=1, groups=42)
        y42 = se_exact(b, self._w_strip(5, 11, 42), self._w_strip(5, 12, 14), "N5-B", pool2x2=True)
        y18 = conv_exact(b18, self._w(5, 3), self._b(5, 4, 18), OP_QUANT[(5, 3)], pad=1, groups=18, minus=True)
        f60 = torch.cat([y42, y18], dim=1)
        # ---------------- N6 / S7 ----------------
        branches = []
        for wi1, bi1, wi5, bi5 in ((0, 16, 7, 8), (27, 37, 9, 10), (1, 2, 11, 12), (3, 4, 13, 14), (5, 6, 15, 17)):
            h = conv_exact(f60, self._w_strip(6, wi1, 60).reshape(self._w(6, wi1).shape[0], 60, 1, 1),
                           self._b(6, bi1, 12), OP_QUANT[(6, wi1)])
            y = conv_exact(h, self._w(6, wi5), self._b(6, bi5, 30), OP_QUANT[(6, wi5)])
            branches.append(y)
        feat_pre = torch.cat(branches, dim=1)
        feat_se = se_exact(feat_pre, self._w_strip(6, 18, 150), self._w_strip(6, 19, 15), "N6")
        # FC 1350->100 with bias 0x100 and q=11
        w20 = self._w_strip(6, 20, 1350)
        b21 = self._b(6, 21, 100)
        acc20 = feat_se.reshape(feat_se.shape[0], -1) @ w20.t() + b21 * float(OP_QUANT[(6, 20)].bias_mul)
        hidden = fixed_epilogue_ste(acc20, OP_QUANT[(6, 20)])
        # Heads
        def head(wi: int, bi: int, rows: int, bs: int, os_: int) -> torch.Tensor:
            hw = self._w(6, wi)
            hb = self._b(6, bi, rows)
            acc = hidden @ hw.t() + hb * float(1 << bs)
            return head_int_exact(acc, os_)

        p_raw = head(22, 23, 4, 6, 7)
        p3_raw = head(26, 28, 2, 5, 7)
        acc29 = hidden @ self._w(6, 29).t() + self._b(6, 30, 1) * float(1 << 6)
        # Exact hardware-like score (Sony sigmoid path); training uses acc29/2^18.
        score_hard = sony_sigmoid_f32(acc29.detach().to(torch.float32) * float(np.float32(1.0 / 262144.0))).to(torch.float64)
        score_logit = acc29 / float(1 << 18)
        a0 = head(31, 32, 1, 2, 6)
        a1 = head(33, 34, 1, 2, 6)
        a2 = head(35, 36, 1, 1, 6)
        out = {
            "p_raw": p_raw,          # [B,4] code units (1/256 grid px)
            "p3_raw": p3_raw,        # [B,2] code units
            "score_logit": score_logit.view(-1),
            "score_hard": score_hard.view(-1),
            "angle_raw": torch.cat([a0, a1, a2], dim=1),
        }
        if return_details:
            out.update({
                "f42": f42,
                "f60": f60,
                "feat_pre": feat_pre,
                "feat_se": feat_se,
                "hidden100": hidden,
                "score_acc29": acc29.view(-1),
            })
        return out

    # ---------------- export helpers ----------------
    def export_int16_stage74_arrays(self) -> dict[int, list[np.ndarray]]:
        """Return all 95 op arrays as stored (padded widths) for manifest files."""
        # Start from original raw files, replace trainable (or all) in stored form.
        manifest = json.loads((self.weights_dir / "manifest.json").read_text(encoding="utf-8"))
        stage_ops = {int(st["nested_index"]): st["ops"] for st in manifest["stages"]}
        out: dict[int, list[np.ndarray]] = {}
        for ni in range(8):
            out[ni] = [np.frombuffer((self.weights_dir / op["file"]).read_bytes(), dtype="<i2").copy()
                       for op in stage_ops[ni]]
        for (ni, oi), p in self.param_refs.items():
            # Recover integer code values (round to nearest, clamp) and reshape to raw stored shape.
            arr = np.rint(p.detach().to(torch.float64).cpu().numpy() * 4096.0)
            arr = np.clip(arr, -32768, 32767).astype(np.int16)
            op = stage_ops[ni][oi]
            d0, d1, d2, d3 = op["dims"]
            raw = np.zeros(int(op["expected_bytes"]) // 2, dtype=np.int16)
            if d1 == 0 and d2 == 0 and d3 == 0:
                raw[:d0] = arr.reshape(-1)[:d0]
            elif d2 == 0 and d3 == 0:
                # Head weight (exact size) or conv3 weight with 2 padded columns.
                tmp = np.zeros((d1, d0), dtype=np.int16)
                if arr.ndim == 2 and arr.shape[0] == d1:
                    real_cols = min(d0, arr.shape[1])
                    tmp[:, :real_cols] = arr[:, :real_cols]
                else:
                    flat = arr.reshape(-1)
                    real_cols = min(d0, flat.size // d1)
                    tmp[:, :real_cols] = flat.reshape(d1, real_cols)
                raw[:] = tmp.reshape(-1)
            elif d0 == 1 and d1 == 1:
                raw[:] = arr.reshape(d3, d2).reshape(-1)
            else:
                kw_pad, kh, cin, cout = d0, d1, d2, d3
                kw_real = 3 if kw_pad == 4 else (5 if kw_pad == 8 else kw_pad)
                tmp = np.zeros((cout, cin, kh, kw_pad), dtype=np.int16)
                tmp[:, :, :, :kw_real] = arr.reshape(cout, cin, kh, kw_real)
                raw[:] = tmp.reshape(-1)
            out[ni][oi] = raw
        return out

    def layout_tensors_int16(self) -> dict[str, np.ndarray]:
        """Export canonical 26 tensors as expected by aed_tool.py pack."""
        result: dict[str, np.ndarray] = {}
        for name, oi in LAYOUT_TO_OP.items():
            key = (6, oi)
            if key in self.param_refs:
                arr = np.rint(self.param_refs[key].detach().to(torch.float64).cpu().numpy() * 4096.0)
                arr = np.clip(arr, -32768, 32767).astype(np.int16)
            else:
                arr = self._stage_tensors[6][oi].astype(np.int16)
            if name.startswith("conv5_b") and name.endswith(".weight"):
                # canonical (30,12,5,5)
                pass
            elif name.startswith("conv5_b") and name.endswith(".bias"):
                arr = arr[:30]
            elif name == "conv3.weight":
                if arr.shape != (100, 1350):
                    arr = arr.reshape(100, -1)[:, :1350]
                arr = arr.reshape(100, 150, 3, 3)
            elif name == "conv3.bias":
                arr = arr[:100]
            elif name.endswith(".weight"):
                # already (rows,100) for heads from infer_real_shape
                pass
            elif name.endswith(".bias"):
                rows = {"r23.bias": 4, "r25.bias": 2, "r28.bias": 2, "r30.bias": 1,
                        "r32.bias": 1, "r34.bias": 1, "r36.bias": 1}[name]
                arr = arr[:rows]
            result[name] = np.ascontiguousarray(arr.astype(np.int16))
        return result


__all__ = [
    "OpQuant", "OP_QUANT", "SeQuant", "SE_QUANT", "Stage74Torch",
    "LAYOUT_TO_OP", "TRAINABLE_RECORDS_26", "WEIGHTS_DIR", "OUT_DIR",
    "warp_roi_corner_u8_torch", "sony_sigmoid_f32", "fake_quant_int16_norm",
]
