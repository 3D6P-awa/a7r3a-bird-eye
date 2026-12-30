#!/usr/bin/env python3
"""R3 bird-eye QAT training on the Stage74 fixed-point graph.

Starts from factory weights (never R1/R2 candidates), supports 72-op all-N0..N6
full unfreeze, text/UI hard negatives, and optional same-domain annotated groups.
Runs entirely offline on PC/GPU. No camera, no Flash, no R1/R2 writes.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = R3 / "scripts"
R1 = ROOT / "backbone_work" / "bird_eye_train_20261229"
WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
CUB = ROOT / "af-train-data" / "cub200_part"
LOCAL = ROOT / "af-train-data" / "native-aed-20261225" / "dataset"

sys.path.insert(0, str(SCRIPTS))
import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
import r3_stage74 as st  # noqa: E402
from r3_same_domain import load_same_domain_groups  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cache(cache_file: Path | None, required: list[str], fallback_file: Path,
               base_cache_file: Path | None = None) -> dict:
    """Load required grayscale images, reusing a read-only base cache where possible.

    New R3 images (text/UI screens, same-domain photos) are appended into a new
    R3 cache only; R1/R2 cache files are never overwritten.
    """
    required = sorted(set(str(Path(p)) for p in required))
    if cache_file is not None and Path(cache_file).exists():
        with Path(cache_file).open("rb") as f:
            cache = pickle.load(f)
        if all(p in cache for p in required):
            return cache
    cache: dict[str, np.ndarray] = {}
    if base_cache_file is not None and Path(base_cache_file).exists():
        with Path(base_cache_file).open("rb") as f:
            base = pickle.load(f)
        for p in required:
            if p in base:
                cache[p] = base[p]
    missing = [p for p in required if p not in cache]
    if missing:
        cache.update(bd.preload_images(missing, cache_file=None, n_threads=10))
    if fallback_file is not None:
        fallback_file = Path(fallback_file)
        fallback_file.parent.mkdir(parents=True, exist_ok=True)
        with fallback_file.open("wb") as f:
            pickle.dump({p: cache[p] for p in required}, f, protocol=4)
    return cache


def load_camera_rows(cam_file: Path | None = None, aux_file: Path | None = None) -> tuple[list[dict], list[dict]]:
    neg_cam = []
    p = cam_file or (R3 / "dataset" / "camera_neg_train_r2b.csv")
    if p.exists():
        for r in bd.read_csv(p):
            r["sample"] = str(r["sample"])
            r["cx"] = float(r["cx"]); r["cy"] = float(r["cy"]); r["side"] = int(float(r["side"]))
            neg_cam.append(r)
    neg_aux = []
    p2 = aux_file or (R3 / "dataset" / "camera_aux_neg_r2b.csv")
    if p2.exists():
        for r in bd.read_csv(p2):
            r["frame"] = str(r.get("frame") or Path(r.get("path", "")).stem)
            r["cx"] = float(r["cx"]); r["cy"] = float(r["cy"]); r["side"] = int(float(r["side"]))
            neg_aux.append(r)
    return neg_cam, neg_aux


def load_textui_rows(textui_file: Path | None = None) -> list[dict]:
    p = textui_file or (R3 / "dataset" / "textui_train.csv")
    rows = []
    if p.exists():
        for r in bd.read_csv(p):
            r["image"] = str(Path(r["image"]))
            r["x0"] = float(r.get("x0", 0.0)); r["y0"] = float(r.get("y0", 0.0))
            r["side"] = float(r.get("side", 64.0))
            rows.append(r)
    return rows


def summarize(m: dict) -> dict:
    return ev.summarize_metrics(m)


def pick(rec: dict, keys: tuple[str, ...]) -> dict:
    return {k: rec.get(k) for k in keys}


R2_REF = {
    "cub_mean": 3.083, "cub_median": 2.339, "cub_hit3": 0.6243, "cub_hit5": 0.8356,
    "cam_mean": 3.747, "cam_median": 2.744, "cam_hit3": 0.543, "cam_hit5": 0.760,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="r3")
    ap.add_argument("--trainable", choices=tuple(st.MODE_KEYS.keys()), default="n4n5_n6")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n45-lr-mult", type=float, default=0.4)
    ap.add_argument("--n03-lr-mult", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--p3-weight", type=float, default=0.20)
    ap.add_argument("--score-weight", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--pair-repeat", type=int, default=8)
    ap.add_argument("--camera-prob", type=float, default=0.78)
    ap.add_argument("--aug-strength", type=float, default=1.0)
    ap.add_argument("--camera-aug-strength", type=float, default=0.75)
    ap.add_argument("--smooth-beta", type=float, default=2.0)
    ap.add_argument("--n-off-neg", type=int, default=800)
    ap.add_argument("--n-hard-neg", type=int, default=1000)
    ap.add_argument("--n-cam-neg", type=int, default=1300)
    ap.add_argument("--n-aux-neg", type=int, default=700)
    ap.add_argument("--n-textui-neg", type=int, default=0)
    ap.add_argument("--n-synth-neg", type=int, default=400)
    ap.add_argument("--same-domain-file", type=Path, default=None,
                    help="same-domain annotated manifest CSV (e.g. same_domain_train.csv)")
    ap.add_argument("--same-domain-prob", type=float, default=0.0,
                    help="probability of drawing a positive from same_domain_file when available")
    ap.add_argument("--single-dual-head", action="store_true")
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--init-checkpoint", type=Path, default=None)
    ap.add_argument("--skip-baseline-eval", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--no-disk-cache", action="store_true")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--samples-per-epoch", type=int, default=0,
                    help="uniform RandomSampler subset size per epoch (0 = full dataset)")
    ap.add_argument("--note", default="")
    ap.add_argument("--optim-keys", default="",
                    help="optional comma-separated ni:oi list; optimize only these params while keeping all params in checkpoint/export")
    ap.add_argument("--camera-neg-file", type=Path, default=None)
    ap.add_argument("--aux-neg-file", type=Path, default=None)
    ap.add_argument("--off-neg-file", type=Path, default=None)
    ap.add_argument("--hard-neg-file", type=Path, default=None)
    ap.add_argument("--textui-neg-file", type=Path, default=None)
    ap.add_argument("--off-neg-weight", type=float, default=0.8)
    ap.add_argument("--hard-neg-weight", type=float, default=1.0)
    ap.add_argument("--cam-neg-weight", type=float, default=1.7)
    ap.add_argument("--aux-neg-weight", type=float, default=1.3)
    ap.add_argument("--synth-neg-weight", type=float, default=0.6)
    ap.add_argument("--textui-neg-weight", type=float, default=2.0)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = R3 / "runs" / args.run_name
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (R3 / "reports").mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} trainable={args.trainable} out_dir={out_dir}", flush=True)

    # ---------- Data ----------
    t0 = time.time()
    annot = bd.load_cub_annotations()
    train_groups = bd.load_cub_groups(CUB / "dataset" / "cub_eye_train_all.csv", annot)
    val_groups = bd.load_cub_groups(CUB / "dataset" / "cub_eye_val_all.csv", annot)
    val_rows = bd.load_manifest_rows(CUB / "dataset" / "cub_eye_val_all.csv")
    local_rows = bd.load_manifest_rows(LOCAL / "local_all56.csv")
    neg_train = bd.load_neg_rows([args.off_neg_file or (LOCAL / "neg_train.csv")])
    neg_hard_train = bd.load_neg_rows([args.hard_neg_file or (R3 / "dataset" / "cub_hard_neg_train.csv")])
    neg_val = bd.load_neg_rows([LOCAL / "neg_val.csv"])
    neg_hard_val = bd.load_neg_rows([R3 / "dataset" / "cub_hard_neg_val.csv"])
    neg_cam_train, neg_aux = load_camera_rows(args.camera_neg_file, args.aux_neg_file)
    neg_textui = load_textui_rows(args.textui_neg_file) if args.n_textui_neg else []
    sd_groups: list[dict] = []
    if args.same_domain_file is not None and Path(args.same_domain_file).exists():
        sd_groups = load_same_domain_groups(Path(args.same_domain_file))
    sd_prob = float(args.same_domain_prob) if sd_groups else 0.0
    print(f"camera neg train rows={len(neg_cam_train)} aux rows={len(neg_aux)} "
          f"textui rows={len(neg_textui)} same_domain_groups={len(sd_groups)} sd_prob={sd_prob}", flush=True)
    synth_dir = LOCAL / "synth_neg"
    synth_paths = sorted(str(p) for p in synth_dir.glob("*.jpg")) if synth_dir.exists() else []

    # Images that only appear in non-positive pools still need cache entries for negatives.
    train_paths = ([g["image"] for g in train_groups] + [g["image"] for g in sd_groups] +
                   [r["image"] for r in neg_train] + [r["image"] for r in neg_textui])
    eval_paths = ([g["image"] for g in val_groups] + [r["image"] for r in local_rows] +
                  [r["image"] for r in neg_val] + [r["image"] for r in neg_hard_val])
    R3_SRC = Path(r"E:\Agent\backbone_work\bird_eye_train_r3_20261229")
    cache_train_file = None if args.no_disk_cache else R3 / "work" / "gray_cache_train_r4.pkl"
    cache_train_base = None if args.no_disk_cache else R3_SRC / "work" / "gray_cache_train_r3.pkl"
    cache_eval_file = None if args.no_disk_cache else R1 / "work" / "gray_cache_eval.pkl"
    cache_train = load_cache(cache_train_file, train_paths,
                             None if args.no_disk_cache else cache_train_file,
                             base_cache_file=cache_train_base)
    cache_eval = load_cache(cache_eval_file, eval_paths,
                            None if args.no_disk_cache else R3 / "work" / "gray_cache_eval_r4.pkl",
                            base_cache_file=cache_eval_file)
    print(f"caches ready in {time.time()-t0:.1f}s train_images={len(cache_train)} eval_images={len(cache_eval)}", flush=True)
    camera_frames = bd.CameraFrames() if neg_cam_train else None
    aux_frames = bd.AuxFrames() if neg_aux else None

    t1 = time.time()
    bundle = ev.prepare_bundle(cache_eval)
    print(f"eval bundle ready in {time.time()-t1:.1f}s counts={json.dumps(bundle['counts'], ensure_ascii=False)}", flush=True)

    # ---------- Model ----------
    model = st.build_model(WEIGHTS_DIR, trainable_mode=args.trainable, device=device, zero_angles=True)
    all_trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optim_key_set: set[tuple[int, int]] = set()
    for tok in (args.optim_keys or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        ni_s, oi_s = tok.split(":", 1)
        optim_key_set.add((int(ni_s), int(oi_s)))
    def _param_key(name: str):
        parts = name.split("_")
        if len(parts) == 3 and parts[0] == "w":
            return (int(parts[1]), int(parts[2]))
        return None
    trainable_params = [(n, p) for n, p in all_trainable_params
                        if (not optim_key_set or _param_key(n) in optim_key_set)]
    if not trainable_params:
        raise RuntimeError(f"--optim-keys selected no params: {args.optim_keys}")
    n6_params = [(n, p) for n, p in trainable_params if n.startswith("w_6_")]
    n45_params = [(n, p) for n, p in trainable_params if n.startswith(("w_4_", "w_5_"))]
    n03_params = [(n, p) for n, p in trainable_params if n.startswith(("w_0_", "w_1_", "w_2_", "w_3_"))]
    print(f"trainable tensors={len(trainable_params)} params={sum(p.numel() for _, p in trainable_params)} "
          f"(N6={len(n6_params)}, N4/N5={len(n45_params)}, N0-N3={len(n03_params)})", flush=True)
    print(f"active optim keys={sorted(optim_key_set) if optim_key_set else 'ALL'}; "
          f"export params={len(model.param_refs)}", flush=True)
    for group_name, arr in (("N6", n6_params), ("N4N5", n45_params), ("N0N3", n03_params)):
        if arr:
            print(f"  {group_name}: {len(arr)} tensors {sum(p.numel() for _, p in arr)} params", flush=True)

    # ---------- Baseline ----------
    base_metrics_path = out_dir / "baseline_metrics.json"
    if args.skip_baseline_eval and base_metrics_path.exists():
        base_metrics = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    else:
        base_model = st.build_model(WEIGHTS_DIR, trainable_mode="n6_18", device=device, zero_angles=True).eval()
        tb = time.time()
        base_metrics = ev.evaluate_bundle(base_model, bundle, device, batch_size=512)
        base_metrics_path.write_text(json.dumps(base_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"baseline eval done in {time.time()-tb:.1f}s", flush=True)
        del base_model
    bs = summarize(base_metrics)
    print("BASELINE official:", json.dumps(pick(bs["cub_val"], ("mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px")), ensure_ascii=False), flush=True)
    print("BASELINE camval:", json.dumps(pick(bs["cam_val"], ("mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px")), ensure_ascii=False), flush=True)

    if args.init_checkpoint is not None:
        init_path = Path(args.init_checkpoint).resolve()
        try:
            init_path.relative_to(R3.resolve())
        except ValueError as exc:
            raise RuntimeError("R3 init checkpoint must live inside the R3 workspace; R1/R2 candidates are forbidden as init") from exc
        ck0 = torch.load(init_path, map_location="cpu", weights_only=False)
        named = dict(model.named_parameters())
        loaded = 0
        for name, val in ck0["params"].items():
            if name in named:
                with torch.no_grad():
                    named[name].copy_(val.float())
                loaded += 1
        print(f"initialized {loaded}/{len(ck0['params'])} params from {init_path} epoch={ck0.get('epoch')}", flush=True)

    dataset = bd.R3TrainDataset(
        train_groups, neg_train, neg_hard_train, cache_train,
        neg_camera=neg_cam_train, camera_frames=camera_frames,
        neg_aux=neg_aux, aux_frames=aux_frames, neg_synth_paths=synth_paths,
        neg_textui=neg_textui, same_domain_groups=sd_groups, same_domain_prob=sd_prob,
        seed=args.seed, n_off_neg=args.n_off_neg, n_hard_neg=args.n_hard_neg,
        n_cam_neg=args.n_cam_neg, n_aux_neg=args.n_aux_neg, n_synth_neg=args.n_synth_neg,
        n_textui_neg=args.n_textui_neg,
        pair_repeat=args.pair_repeat, camera_prob=args.camera_prob,
        aug_strength=args.aug_strength, camera_aug_strength=args.camera_aug_strength,
        single_dual_head=args.single_dual_head,
        neg_weights={"off": args.off_neg_weight, "hard": args.hard_neg_weight,
                     "cam": args.cam_neg_weight, "aux": args.aux_neg_weight,
                     "synth": args.synth_neg_weight, "textui": args.textui_neg_weight},
    )
    param_groups = []
    if n6_params:
        param_groups.append({"params": [p for _, p in n6_params], "lr": args.lr, "name": "N6"})
    if n45_params:
        param_groups.append({"params": [p for _, p in n45_params], "lr": args.lr * args.n45_lr_mult, "name": "N4N5"})
    if n03_params:
        param_groups.append({"params": [p for _, p in n03_params], "lr": args.lr * args.n03_lr_mult, "name": "N0N3"})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    effective_len = len(dataset)
    if args.samples_per_epoch:
        effective_len = min(effective_len, int(args.samples_per_epoch))
    elif args.max_steps_per_epoch:
        effective_len = min(effective_len, args.max_steps_per_epoch * args.batch_size)
    steps_per_epoch = max(1, math.ceil(effective_len / args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(round(steps_per_epoch * args.warmup_epochs)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.2 + 0.8 * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    best_metrics = {
        "official": {"score": float("inf"), "epoch": -1},
        "cam": {"score": float("inf"), "epoch": -1},
        "combo": {"score": float("inf"), "epoch": -1},
        "noharm": {"score": float("inf"), "epoch": -1},
        "noharm_soft": {"score": float("inf"), "epoch": -1},
        "cam_noharm": {"score": float("inf"), "epoch": -1},
    }
    log_path = out_dir / "train.log"
    log_f = log_path.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    log(f"dataset: pos_groups={len(train_groups)} (pair={sum(g['mode']=='pair' for g in train_groups)}) pos_instances={len(dataset.pos_groups)} same_domain_groups={len(sd_groups)} same_domain_prob={sd_prob} textui_rows={len(neg_textui)} neg_per_epoch={len(dataset.neg_sample)} total_per_epoch={len(dataset)}")
    log(f"camera_neg_train={len(neg_cam_train)} aux_neg={len(neg_aux)} synth={len(synth_paths)} textui_sample={dataset.n_textui_neg}")
    log(f"args: {vars(args)}")

    def eval_and_record(ep: int):
        t_eval = time.time()
        metrics = ev.evaluate_bundle(model, bundle, device, batch_size=512)
        eval_s = time.time() - t_eval
        sm = summarize(metrics)
        cv = sm["cub_val"]; cam = sm["cam_val"]; loc = sm["local56_best_eye"]
        no = sm["neg_official"]; nh = sm["neg_hard"]; nc = sm["neg_camera"]
        return metrics, sm, eval_s, cv, cam, loc, no, nh, nc

    for ep in range(args.epochs):
        t_ep = time.time()
        dataset.resample_negatives(ep)
        # uniform random subset per epoch for fast backbone fine-tunes / smoke runs
        if args.samples_per_epoch:
            nsamp = min(len(dataset), int(args.samples_per_epoch))
            sampler = torch.utils.data.RandomSampler(dataset, replacement=False, num_samples=nsamp)
            loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
        elif args.max_steps_per_epoch:
            nsamp = min(len(dataset), args.max_steps_per_epoch * args.batch_size)
            sampler = torch.utils.data.RandomSampler(dataset, replacement=False, num_samples=nsamp)
            loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
        else:
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
        model.train()
        tot = {"loss": 0.0, "eye": 0.0, "p3": 0.0, "score": 0.0, "n": 0,
               "pos_n": 0, "pos_score": 0.0, "off_n": 0, "off_score": 0.0,
               "hard_n": 0, "hard_score": 0.0, "cam_n": 0, "cam_score": 0.0,
               "aux_n": 0, "aux_score": 0.0, "synth_n": 0, "synth_score": 0.0,
               "textui_n": 0, "textui_score": 0.0,
               "train_eye_err": 0.0, "train_eye_count": 0}
        for bi, batch in enumerate(loader):
            x = batch["x64"].to(device)
            p1 = batch["p1"].to(device); p2 = batch["p2"].to(device); p3 = batch["p3"].to(device)
            m1 = batch["m1"].to(device); m2 = batch["m2"].to(device); m3 = batch["m3"].to(device)
            is_pos = batch["is_pos"].to(device)
            neg_w = batch["neg_weight"].to(device)
            neg_kind = batch["neg_kind"].to(device)
            out = model(x)
            pred1 = out["p_raw"][:, 0:2] / 256.0
            pred2 = out["p_raw"][:, 2:4] / 256.0
            pred3 = out["p3_raw"] / 256.0
            t1 = p1 / 256.0; t2 = p2 / 256.0; t3 = p3 / 256.0
            l1 = F.smooth_l1_loss(pred1, t1, beta=args.smooth_beta, reduction="none").mean(dim=1)
            l2 = F.smooth_l1_loss(pred2, t2, beta=args.smooth_beta, reduction="none").mean(dim=1)
            l3 = F.smooth_l1_loss(pred3, t3, beta=args.smooth_beta, reduction="none").mean(dim=1)
            eye_loss = ((l1 * m1 + l2 * m2).sum()) / (m1 + m2).sum().clamp_min(1.0)
            p3_loss = (l3 * m3).sum() / m3.sum().clamp_min(1.0)
            score_vec = F.binary_cross_entropy_with_logits(out["score_logit"], is_pos, reduction="none")
            score_loss = (score_vec * neg_w).sum() / neg_w.sum().clamp_min(1e-6)
            loss = eye_loss + args.p3_weight * p3_loss + args.score_weight * score_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable_params], args.grad_clip)
            opt.step()
            sched.step()
            B = x.shape[0]
            with torch.no_grad():
                pos_mask = is_pos > 0.5
                e1 = torch.sqrt(((pred1.detach() - t1) ** 2).sum(dim=1))
                e2 = torch.sqrt(((pred2.detach() - t2) ** 2).sum(dim=1))
                em = ((e1 * (m1 > 0.5).float()) + (e2 * (m2 > 0.5).float())) / ((m1 > 0.5).float() + (m2 > 0.5).float()).clamp_min(1.0)
                em_pos = em * pos_mask.float()
                cnt = int(((m1 > 0.5).float() + (m2 > 0.5).float()).sum().item() * 0)  # placeholder
                valid_eye_sum = (((m1 > 0.5).float() + (m2 > 0.5).float()) * pos_mask.float()).sum().clamp_min(1.0)
                tot["train_eye_err"] += float(em_pos.sum().item())
                tot["train_eye_count"] += int(valid_eye_sum.item())
                sc = out["score_hard"].detach()
                if pos_mask.any():
                    tot["pos_score"] += float(sc[pos_mask].sum().item()); tot["pos_n"] += int(pos_mask.sum().item())
                for code, key in ((1, "off"), (2, "hard"), (3, "cam"), (4, "aux"), (5, "synth"), (6, "textui")):
                    mk = neg_kind == code
                    if mk.any():
                        tot[key + "_score"] += float(sc[mk].sum().item()); tot[key + "_n"] += int(mk.sum().item())
            tot["loss"] += float(loss.item()) * B
            tot["eye"] += float(eye_loss.item()) * B
            tot["p3"] += float(p3_loss.item()) * B
            tot["score"] += float(score_loss.item()) * B
            tot["n"] += B
        train_rec = {
            "loss": tot["loss"] / max(1, tot["n"]),
            "eye_loss": tot["eye"] / max(1, tot["n"]),
            "p3_loss": tot["p3"] / max(1, tot["n"]),
            "score_loss": tot["score"] / max(1, tot["n"]),
            "train_eye_mean_grid_px": tot["train_eye_err"] / max(1, tot["train_eye_count"]),
            "pos_mean_score": tot["pos_score"] / max(1, tot["pos_n"]),
            "off_mean_score": tot["off_score"] / max(1, tot["off_n"]),
            "hard_mean_score": tot["hard_score"] / max(1, tot["hard_n"]),
            "cam_mean_score": tot["cam_score"] / max(1, tot["cam_n"]),
            "aux_mean_score": tot["aux_score"] / max(1, tot["aux_n"]),
            "synth_mean_score": tot["synth_score"] / max(1, tot["synth_n"]),
            "textui_mean_score": tot["textui_score"] / max(1, tot["textui_n"]),
            "lr_n6": opt.param_groups[0]["lr"],
        }
        if (ep + 1) % max(1, args.eval_every) == 0 or ep == args.epochs - 1:
            metrics, sm, eval_s, cv, cam, loc, no, nh, nc = eval_and_record(ep)
        else:
            metrics, sm, eval_s = None, None, 0.0
        rec = {"epoch": ep + 1, "train": train_rec}
        if metrics is not None:
            rec.update({
                "cub_val": {k: cv[k] for k in ("mean_grid_px", "median_grid_px", "p90_grid_px", "hit@3_grid_px", "hit@5_grid_px", "mean_abs_px", "mean_roi_norm")},
                "cam_val": {k: cam[k] for k in ("mean_grid_px", "median_grid_px", "p90_grid_px", "hit@3_grid_px", "hit@5_grid_px", "mean_abs_px", "mean_roi_norm")},
                "cam_val_anat": {k: sm["cam_val_anat"][k] for k in ("mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px")},
                "cam_val_best_eye": {k: sm["cam_val_best_eye"][k] for k in ("mean_grid_px", "hit@3_grid_px", "hit@5_grid_px")},
                "cub_pair": {k: sm["cub_pair_val_eyes"].get(k) for k in ("count", "mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px")},
                "local56": {k: loc[k] for k in ("mean_grid_px", "median_grid_px", "p90_grid_px", "hit@3_grid_px", "hit@5_grid_px")},
                "neg_official_frac_gt_0.9": no.get("frac_gt_0.9"), "neg_official_mean": no.get("mean"),
                "neg_hard_frac_gt_0.9": nh.get("frac_gt_0.9"), "neg_hard_mean": nh.get("mean"),
                "neg_cam_mean": nc.get("mean"), "neg_cam_frac_gt_0.6": nc.get("frac_gt_0.6"),
                "cub_pos_score_mean": sm["cub_val_score"].get("mean"), "cam_val_pos_score_mean": sm["cam_val_score"].get("mean"),
                "local56_score_mean": sm["local56_score"].get("mean"),
                "elapsed_eval_s": round(eval_s, 2),
            })
        history.append(rec)
        (out_dir / "metrics_epochs.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        if metrics is not None:
            (out_dir / f"metrics_ep{ep+1:02d}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        ckpt = {
            "epoch": ep + 1,
            # Save every parameter in the graph, including frozen params copied
            # from the init checkpoint, so export is a complete standalone state.
            "params": {n: p.detach().cpu().clone() for n, p in model.named_parameters()},
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "train_record": train_rec,
            "trainable_mode": args.trainable,
            "optim_keys": sorted([list(k) for k in optim_key_set]),
        }
        torch.save(ckpt, out_dir / f"params_ep{ep+1:02d}.pt")
        if metrics is not None:
            off_mean = cv["mean_grid_px"]; cam_mean = cam["mean_grid_px"]
            off_h3 = cv["hit@3_grid_px"]; cam_h3 = cam["hit@3_grid_px"]
            combo = 0.5 * (off_mean + cam_mean) + 1.0 * ((1.0 - off_h3) + (1.0 - cam_h3))
            combo += 3.0 * max(0.0, off_mean - R2_REF["cub_mean"]) + 3.0 * max(0.0, cam_mean - R2_REF["cam_mean"])
            noharm_ok = (cv["mean_grid_px"] <= R2_REF["cub_mean"] and cv["median_grid_px"] <= R2_REF["cub_median"]
                         and cv["hit@3_grid_px"] >= R2_REF["cub_hit3"] and cv["hit@5_grid_px"] >= R2_REF["cub_hit5"])
            noharm_soft_ok = (cv["mean_grid_px"] <= R2_REF["cub_mean"] and cv["median_grid_px"] <= R2_REF["cub_median"])
            cam_noharm_ok = (cam["mean_grid_px"] <= R2_REF["cam_mean"] and cam["median_grid_px"] <= R2_REF["cam_median"]
                             and cam["hit@3_grid_px"] >= R2_REF["cam_hit3"] and cam["hit@5_grid_px"] >= R2_REF["cam_hit5"])
            candidates = {
                "official": (off_mean, cv),
                "cam": (cam_mean, cam),
                "combo": (combo, sm),
                "noharm": (cam_mean if noharm_ok else float("inf"), sm),
                "noharm_soft": (cam_mean if noharm_soft_ok else float("inf"), sm),
                "cam_noharm": (off_mean if cam_noharm_ok else float("inf"), sm),
            }
            for key, (score, _) in candidates.items():
                if score < best_metrics[key]["score"]:
                    best_metrics[key] = {"score": float(score), "epoch": ep + 1}
                    torch.save(ckpt, out_dir / f"best_{key}.pt")
                    (out_dir / f"best_{key}_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            log(
                f"ep {ep+1:02d}/{args.epochs} loss={train_rec['loss']:.4f} eye={train_rec['eye_loss']:.3f} p3={train_rec['p3_loss']:.3f} "
                f"sc={train_rec['score_loss']:.4f} tr_err={train_rec['train_eye_mean_grid_px']:.3f} "
                f"| OFF mean={off_mean:.3f} med={cv['median_grid_px']:.3f} p90={cv['p90_grid_px']:.3f} h3={off_h3:.4f} h5={cv['hit@5_grid_px']:.4f} "
                f"| CAM mean={cam_mean:.3f} med={cam['median_grid_px']:.3f} p90={cam['p90_grid_px']:.3f} h3={cam_h3:.4f} h5={cam['hit@5_grid_px']:.4f} "
                f"| pair={sm['cub_pair_val_eyes'].get('mean_grid_px', float('nan')):.3f} local={loc['mean_grid_px']:.3f} "
                f"| pos_s={train_rec['pos_mean_score']:.3f} off={train_rec['off_mean_score']:.3f} hard={train_rec['hard_mean_score']:.3f} "
                f"cam={train_rec['cam_mean_score']:.3f} aux={train_rec['aux_mean_score']:.3f} textui={train_rec['textui_mean_score']:.3f} "
                f"| neg>0.9={no.get('frac_gt_0.9')} hard>0.9={nh.get('frac_gt_0.9')} camval_mean={nc.get('mean')} "
                f"| combo={combo:.3f} noharm={noharm_ok} t={time.time()-t_ep:.1f}s"
            )
        else:
            log(f"ep {ep+1:02d}/{args.epochs} loss={train_rec['loss']:.4f} train_eye={train_rec['train_eye_mean_grid_px']:.3f} "
                f"pos_s={train_rec['pos_mean_score']:.3f} cam_s={train_rec['cam_mean_score']:.3f} (no eval) t={time.time()-t_ep:.1f}s")

    log(f"done: best={json.dumps(best_metrics)}")
    args_json = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    summary = {
        "status": "PC_QAT_CANDIDATE_ROUND3_NOT_HARDWARE_VERIFIED",
        "trained_scope": args.trainable,
        "trainable_tensor_count": len(trainable_params),
        "trainable_ops": sorted([list(k) for k in model.trainable_ops]),
        "optim_keys": sorted([list(k) for k in optim_key_set]),
        "export_param_refs": len(model.param_refs),
        "trainable_params": [{"name": n, "shape": list(p.shape), "numel": p.numel()} for n, p in trainable_params],
        "args": args_json,
        "same_domain": {"file": None if args.same_domain_file is None else str(args.same_domain_file),
                        "groups": len(sd_groups), "probability": sd_prob},
        "textui": {"rows_in_pool": len(neg_textui), "rows_sampled_per_epoch": dataset.n_textui_neg},
        "selection_thresholds": {"tlow": 0.4928, "thigh": 0.8, "time_window_ms": 0,
                                 "reference_r2": R2_REF},
        "best": best_metrics,
        "baseline": summarize(base_metrics),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
