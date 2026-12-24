"""Masked-pose pretraining and leave-one-signer-out fine-tuning.

    python -m bisindo_depth.train pretrain --cache a.npz [--cache b.npz] --steps 20000 --out ckpt.pt
    python -m bisindo_depth.train finetune --cache wl.npz --test-signer banten0 [--init ckpt.pt] --out res.json

Pretraining uses a fixed optimisation budget (steps), so sources of different sizes get equal
compute; multi-source pretraining samples sources uniformly. Fine-tuning never evaluates the
held-out signer before the final epoch (no model selection on the test signer).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .cache import ClipCache
from .data import SEQ_LEN, ClipDataset, InputSpec
from .model import SignModel, span_mask


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _load_subset(cache: ClipCache, subset: str | None) -> list[int]:
    if not subset:
        return list(range(len(cache)))
    keep = set(json.loads(Path(subset).read_text()))
    return [i for i, c in enumerate(cache.clips) if c["clip_id"] in keep]


def _seed(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.Generator().manual_seed(seed)


def _spec(args: argparse.Namespace) -> InputSpec:
    return InputSpec(channels=args.channels, smooth_xy=args.smooth_xy, smooth_z=args.smooth_z,
                     z_std=getattr(args, "z_std", False))


def _check_spec(ckpt: dict, spec: InputSpec) -> None:
    if ckpt.get("channels", "xy") != spec.channels:
        raise SystemExit(f"checkpoint channels {ckpt.get('channels', 'xy')!r} != requested {spec.channels!r}")


def pretrain(args: argparse.Namespace) -> dict:
    gen = _seed(args.seed)
    device = _device()
    caches = [ClipCache.load(p) for p in args.cache]
    subsets = args.subset or [None] * len(caches)
    items, weights = [], []
    for cache, subset in zip(caches, subsets):
        idx = _load_subset(cache, subset)
        items += [(cache, i) for i in idx]
        weights += [1.0 / len(idx)] * len(idx)
    num_points = caches[0].num_points
    spec = _spec(args)
    dataset = ClipDataset(items, train=True, seed=args.seed, spec=spec)
    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch, replacement=True, generator=gen)
    loader = DataLoader(dataset, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        worker_init_fn=dataset.reseed, drop_last=True, persistent_workers=args.workers > 0)
    model = SignModel(num_points, in_ch=len(spec.channels)).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device)
        _check_spec(ckpt, spec)
        model.load_state_dict(ckpt["model"], strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    log = []
    model.train()
    t0 = time.time()
    for step, batch in enumerate(loader):
        for g in opt.param_groups:
            g["lr"] = args.lr * _cosine(step, args.steps, args.warmup)
        xy, conf = batch["xy"].to(device), batch["conf"].to(device)
        fmask = span_mask(xy.shape[0], SEQ_LEN, args.mask_ratio, gen).to(device)
        drop = (torch.rand(conf.shape, generator=gen) < args.point_drop).to(device) & (conf > 0)
        inp_conf = conf * (~drop)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.reconstruct(xy * inp_conf.unsqueeze(-1), inp_conf, fmask)
        target_w = conf * (fmask.unsqueeze(-1) | drop)  # loss on masked frames + dropped points
        loss = ((pred.float() - xy) ** 2).sum(-1).mul(target_w).sum() / target_w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            log.append({"step": step, "loss": float(loss), "sec": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "num_points": num_points, "channels": spec.channels,
                "args": vars(args), "log": log}, out)
    return {"checkpoint": str(out), "final_loss": log[-1]["loss"], "clips": len(items)}


def finetune(args: argparse.Namespace) -> dict:
    gen = _seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = _device()
    cache = ClipCache.load(args.cache[0])
    glosses = sorted({c["label"] for c in cache.clips})
    train_idx = [i for i, c in enumerate(cache.clips) if c["signer"] != args.test_signer]
    test_idx = [i for i, c in enumerate(cache.clips) if c["signer"] == args.test_signer]
    if not test_idx:
        raise SystemExit(f"no clips for test signer {args.test_signer}")
    if args.k:  # learning curve: k clips per (signer, gloss) from the training signers
        groups: dict[tuple, list[int]] = {}
        for i in train_idx:
            groups.setdefault((cache.clips[i]["signer"], cache.clips[i]["label"]), []).append(i)
        train_idx = sorted(j for g in groups.values() for j in rng.choice(g, min(args.k, len(g)), replace=False))
    labels = [cache.clips[i]["label"] for i in range(len(cache))]
    spec = _spec(args)
    train_ds = ClipDataset([(cache, i) for i in train_idx], [labels[i] for i in train_idx], train=True,
                           seed=args.seed, spec=spec)
    test_ds = ClipDataset([(cache, i) for i in test_idx], [labels[i] for i in test_idx], train=False, spec=spec)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, generator=gen, num_workers=args.workers,
                        worker_init_fn=train_ds.reseed, drop_last=len(train_ds) > args.batch)
    model = SignModel(cache.num_points, num_classes=len(glosses), in_ch=len(spec.channels)).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device)
        _check_spec(ckpt, spec)
        state = ckpt["model"]
        missing, _ = model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head.")}, strict=False)
        assert all(k.startswith("head.") for k in missing), missing
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total = args.epochs * len(loader)
    step = 0
    model.train()
    for _ in range(args.epochs):
        for batch in loader:
            for g in opt.param_groups:
                g["lr"] = args.lr * _cosine(step, total, max(1, total // 20))
            xy, conf, y = batch["xy"].to(device), batch["conf"].to(device), batch["label"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.classify(xy, conf)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
    model.eval()
    preds, top5, ys = [], [], []
    with torch.no_grad():
        for batch in DataLoader(test_ds, batch_size=128):
            logits = model.classify(batch["xy"].to(device), batch["conf"].to(device)).float()
            preds += logits.argmax(1).cpu().tolist()
            top5 += logits.topk(5, 1).indices.cpu().tolist()
            ys += batch["label"].tolist()
    acc = float(np.mean(np.array(preds) == np.array(ys)))
    acc5 = float(np.mean([y in t for y, t in zip(ys, top5)]))
    result = {
        "test_signer": args.test_signer, "init": args.init, "k": args.k, "seed": args.seed, "input": spec.tag,
        "train_clips": len(train_idx), "test_clips": len(test_idx), "top1": acc, "top5": acc5,
        "predictions": [{"clip_id": cache.clips[i]["clip_id"], "label": y, "pred": p}
                        for i, y, p in zip(test_idx, ys, preds)],
        "args": vars(args),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return {k: result[k] for k in ("test_signer", "init", "k", "seed", "top1", "top5")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pretrain", "finetune"):
        s = sub.add_parser(name)
        s.add_argument("--cache", action="append", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--init", default=None)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--workers", type=int, default=4)
        s.add_argument("--channels", default="xy", help="axes the model sees: xy, xyz, x, y, z")
        s.add_argument("--smooth-xy", type=float, default=0.0, help="Gaussian sigma (frames) on x, y")
        s.add_argument("--smooth-z", type=float, default=0.0, help="Gaussian sigma (frames) on z")
        s.add_argument("--z-std", action="store_true", help="per-clip standardisation of z")
    pre = sub.choices["pretrain"]
    pre.add_argument("--subset", action="append", default=None, help="JSON list of clip_ids per --cache")
    pre.add_argument("--steps", type=int, default=20000)
    pre.add_argument("--batch", type=int, default=64)
    pre.add_argument("--lr", type=float, default=5e-4)
    pre.add_argument("--warmup", type=int, default=1000)
    pre.add_argument("--mask-ratio", type=float, default=0.4)
    pre.add_argument("--point-drop", type=float, default=0.1)
    ft = sub.choices["finetune"]
    ft.add_argument("--test-signer", required=True)
    ft.add_argument("--k", type=int, default=0, help="clips per (signer, gloss); 0 = all")
    ft.add_argument("--epochs", type=int, default=60)
    ft.add_argument("--batch", type=int, default=32)
    ft.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args(argv)
    print(json.dumps(pretrain(a) if a.cmd == "pretrain" else finetune(a)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
