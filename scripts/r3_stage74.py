#!/usr/bin/env python3
"""R2 Stage74 fixed-point model: configurable trainable op set across N0-N6.

Reuses the verified Stage74-equivalent graph copied into this workspace
(`stage74_torch.py`, identical semantics to R1).  The only change here is
that arbitrary op records can be promoted from frozen buffers to trainable
QAT parameters, including N0-N5 records needed for partial backbone unfreezing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import stage74_torch as st  # noqa: E402

WEIGHTS_DIR = st.WEIGHTS_DIR

ANGLE_OPS = {(6, 31), (6, 32), (6, 33), (6, 34), (6, 35), (6, 36)}
DROPPED_OPS = {(6, 24), (6, 25)}
N6_TRAINABLE_18 = {
    (6, 7), (6, 8), (6, 9), (6, 10), (6, 11), (6, 12), (6, 13), (6, 14), (6, 15), (6, 17),
    (6, 20), (6, 21),
    (6, 22), (6, 23), (6, 26), (6, 28), (6, 29), (6, 30),
}
N4_OPS = {(4, i) for i in range(4)}
N5_OPS = {(5, i) for i in range(16)}
N0_N3_OPS = {(0, i) for i in range(6)} | {(1, i) for i in range(4)} | {(2, i) for i in range(4)} | {(3, i) for i in range(8)}
N0_N5_OPS = N0_N3_OPS | N4_OPS | N5_OPS
N6_SE_AND_PRE_OPS = {(6, i) for i in range(38)} - N6_TRAINABLE_18 - ANGLE_OPS - DROPPED_OPS

MODE_KEYS = {
    "n6_18": set(N6_TRAINABLE_18),
    "n4n5_n6": set(N4_OPS) | set(N5_OPS) | set(N6_TRAINABLE_18),
    "n0n5_n6": set(N0_N5_OPS) | set(N6_TRAINABLE_18),
    "all_n0n6": set(N0_N5_OPS) | set(N6_TRAINABLE_18) | set(N6_SE_AND_PRE_OPS),
}


def trainable_keys(mode: str) -> set[tuple[int, int]]:
    if mode not in MODE_KEYS:
        raise ValueError(f"unknown trainable mode {mode!r}; choose from {sorted(MODE_KEYS)}")
    return set(MODE_KEYS[mode])


class Stage74R2(st.Stage74Torch):
    """Stage74Torch with arbitrary trainable op set (nested 0..6)."""

    def __init__(
        self,
        weights_dir: Path = WEIGHTS_DIR,
        *,
        trainable_mode: str = "n4n5_n6",
        keys: set[tuple[int, int]] | None = None,
        device: str | torch.device = "cpu",
        zero_angles: bool = True,
    ):
        super().__init__(weights_dir, trainable="none", device="cpu")
        self.trainable_mode = trainable_mode
        self.trainable_ops = set(trainable_keys(trainable_mode)) if keys is None else set(keys)
        for key in sorted(self.trainable_ops):
            ni, oi = key
            if ni > 6:
                raise ValueError(f"N7 is not part of N0-N6 graph: {key}")
            arr = self._stage_tensors[ni][oi]
            # Remove frozen buffer and promote to trainable normalized parameter.
            del self._buffers[f"f_{ni}_{oi}"]
            if f"f_{ni}_{oi}" in self.frozen_refs:
                del self.frozen_refs[f"f_{ni}_{oi}"]
            p = nn.Parameter(torch.as_tensor(arr.astype(np.float32) / 4096.0, dtype=torch.float32))
            self.register_parameter(f"w_{ni}_{oi}", p)
            self.param_refs[key] = p
        # Angle heads are never part of the active trainable set, but they must
        # still be explicitly parameterised in the export so the neutral-zero
        # variant writes zeros into the six N6 angle records (R1's convention).
        for key in sorted(ANGLE_OPS):
            if key in self.param_refs:
                self.param_refs[key].requires_grad_(False)
                continue
            ni, oi = key
            del self._buffers[f"f_{ni}_{oi}"]
            if f"f_{ni}_{oi}" in self.frozen_refs:
                del self.frozen_refs[f"f_{ni}_{oi}"]
            arr = self._stage_tensors[ni][oi]
            init = np.zeros_like(arr, dtype=np.float32) if zero_angles else (arr.astype(np.float32) / 4096.0)
            p = nn.Parameter(torch.as_tensor(init, dtype=torch.float32), requires_grad=False)
            self.register_parameter(f"w_{ni}_{oi}", p)
            self.param_refs[key] = p
        if zero_angles:
            self.zero_angle_heads()
        self.to(torch.device(device))

    def zero_angle_heads(self) -> None:
        """Set the six N6 angle-head parameters to exactly zero (neutral 0 deg)."""
        for key in ANGLE_OPS:
            if key in self.param_refs:
                with torch.no_grad():
                    self.param_refs[key].zero_()

    def freeze_op24(self) -> None:
        for key in DROPPED_OPS:
            if key in self.param_refs:
                self.param_refs[key].requires_grad_(False)


def build_model(
    weights_dir: Path = WEIGHTS_DIR,
    *,
    trainable_mode: str = "n4n5_n6",
    device: str | torch.device = "cpu",
    zero_angles: bool = True,
) -> Stage74R2:
    model = Stage74R2(weights_dir, trainable_mode=trainable_mode, device=device, zero_angles=zero_angles)
    model.freeze_op24()
    return model


__all__ = [
    "Stage74R2", "build_model", "trainable_keys", "MODE_KEYS", "ANGLE_OPS", "DROPPED_OPS",
    "N6_TRAINABLE_18", "N4_OPS", "N5_OPS", "N0_N3_OPS", "N0_N5_OPS", "WEIGHTS_DIR",
]
