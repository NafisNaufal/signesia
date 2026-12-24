"""Resumable fine-tuning grid: variants x arms x k x held-out signers x seeds.

    python -m bisindo_depth.grid \
        --variant D0=runs/cache/wl_body_hands-raw.npz \
        --variant D3=runs/cache/wl_body_hands-raw-zanchored.npz,channels=xyz \
        --variant D4s2=runs/cache/wl_body_hands-raw-zanchored.npz,channels=xyz,sz=2 \
        --arm scratch --arm P1=runs/ckpt/p1.pt --out runs/finetune --shard 0/2

A variant = one input condition (cache + channels + smoothing); an arm = one initialisation.
A pretrained arm only runs on variants with the channels it was pretrained on. Jobs are
enumerated in a fixed order and split by ``--shard i/n`` (one shard per GPU); existing result
files are skipped, so a crashed grid can simply be restarted.
Output: ``<out>/<variant>/<arm>/k<k>/<signer>_seed<seed>.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from .train import finetune


def parse_variant(text: str) -> dict:
    name, rest = text.split("=", 1)
    cache, *opts = rest.split(",")
    spec = {"name": name, "cache": cache, "channels": "xy", "sz": 0.0, "sxy": 0.0, "zstd": 0.0}
    for opt in opts:
        key, value = opt.split("=", 1)
        spec[key] = value if key == "channels" else float(value)
    return spec


def ckpt_channels(path: str | None) -> str | None:
    return None if path is None else torch.load(path, map_location="cpu").get("channels", "xy")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", action="append", required=True, help="NAME=CACHE[,channels=xyz][,sz=S][,sxy=S][,zstd=1]")
    p.add_argument("--arm", action="append", required=True, help="NAME=CKPT, or 'scratch'")
    p.add_argument("--signer", action="append", default=None)
    p.add_argument("--seed", action="append", type=int, default=None)
    p.add_argument("--k", action="append", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr-scratch", type=float, default=3e-4)
    p.add_argument("--lr-pretrained", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    variants = [parse_variant(v) for v in a.variant]
    arms = [(s, None) if s == "scratch" else tuple(s.split("=", 1)) for s in a.arm]
    arm_channels = {name: ckpt_channels(ckpt) for name, ckpt in arms}
    # WL-BISINDO signer 0 covers only labels 0-11, so (as in the original paper's four SI
    # configurations) only signers 1-4 are held out; signer 0 always stays in training.
    signers = a.signer or [f"banten{i}" for i in range(1, 5)]
    seeds = a.seed or [0, 1, 2]
    ks = a.k or [0]
    shard, n_shards = (int(x) for x in a.shard.split("/"))
    combos = [(v, arm) for v, arm in itertools.product(variants, arms)
              if arm_channels[arm[0]] in (None, v["channels"])]
    jobs = list(itertools.product(combos, ks, signers, seeds))
    for i, ((v, (arm, ckpt)), k, signer, seed) in enumerate(jobs):
        if i % n_shards != shard:
            continue
        out = Path(a.out) / v["name"] / arm / f"k{k}" / f"{signer}_seed{seed}.json"
        if out.exists():
            continue
        ns = argparse.Namespace(
            cache=[v["cache"]], out=str(out), init=ckpt, seed=seed, workers=a.workers, test_signer=signer,
            k=k, epochs=a.epochs, batch=32, lr=a.lr_scratch if ckpt is None else a.lr_pretrained,
            channels=v["channels"], smooth_xy=v["sxy"], smooth_z=v["sz"], z_std=bool(v["zstd"]),
        )
        print(json.dumps({"variant": v["name"], "arm": arm, **finetune(ns)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
