"""Evaluate depth reconstruction variants on the 1,033-clip dictionary, label-free (RQ4).

Split-half cross-validation: clips are split into two halves by sorted index parity; the
``calibrated`` mode's alphas are fitted (bone-rigidity optimum on a grid) on one half and
scored on the other, and vice versa, so no score uses alphas fitted on the same clips.

Scores per mode (lower = better unless noted), on held-out clips:
* arm / hand bone CV        std/mean of 3D bone length within a clip (rigidity)
* wrist z HF ratio          sum(2nd diff^2)/sum(1st diff^2) of wrist depth (temporal noise)
* wrist depth span          p95-p5 of wrist z within a clip, in shoulder widths (a seated
                            signer's hands move well under ~1.5 shoulder widths in depth)
* left/right asymmetry      median |log(len_left / len_right)| over mirrored bone pairs: the
                            same signer's two arms / hands have equal true bone lengths
* ``world_sz<s>``           world mode with masked Gaussian smoothing (sigma s frames) of z

    python -m bisindo_depth.depth_eval data/pose_original --out results/depth_eval_dictionary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.pose_io import Pose

from .bone_consistency import _ARM, _HAND
from .depth_repair import reconstruct

ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
_LH, _RH = 501, 522
ARM = list(_ARM)
HANDS = [(_LH + a, _LH + b) for a, b in _HAND] + [(_RH + a, _RH + b) for a, b in _HAND]


def _det(conf, i):
    return conf[:, i] > (0.5 if i < 33 else 0.0)


def _cvs(d, conf, bones, use_z=True):
    out = []
    for a, b in bones:
        ok = _det(conf, a) & _det(conf, b)
        if ok.sum() < 5:
            continue
        diff = d[ok, a] - d[ok, b]
        if not use_z:
            diff = diff[:, :2]
        length = np.linalg.norm(diff, axis=-1)
        if length.mean() > 1e-9:
            out.append(length.std() / length.mean())
    return out


def _wrist_stats(d, conf):
    hf, span = [], []
    ok_sh = (conf[:, 11] > 0.5) & (conf[:, 12] > 0.5)
    shoulder = np.median(np.linalg.norm(d[ok_sh, 11, :2] - d[ok_sh, 12, :2], axis=-1)) if ok_sh.any() else np.nan
    for w in (15, 16):
        ok = _det(conf, w)
        z = d[:, w, 2]
        ok3, ok2 = ok[2:] & ok[1:-1] & ok[:-2], ok[1:] & ok[:-1]
        d2, d1 = z[2:] - 2 * z[1:-1] + z[:-2], z[1:] - z[:-1]
        if ok3.sum() >= 3 and (d1[ok2] ** 2).sum() > 0:
            hf.append((d2[ok3] ** 2).sum() / (d1[ok2] ** 2).sum())
        if ok.sum() >= 5 and np.isfinite(shoulder) and shoulder > 0:
            span.append((np.percentile(z[ok], 95) - np.percentile(z[ok], 5)) / shoulder)
    return hf, span


def _asym(d, conf, use_z=True):
    pairs = [((11, 13), (12, 14)), ((13, 15), (14, 16))] + [((_LH + a, _LH + b), (_RH + a, _RH + b)) for a, b in _HAND]
    out = []
    for (la, lb), (ra, rb) in pairs:
        okl, okr = _det(conf, la) & _det(conf, lb), _det(conf, ra) & _det(conf, rb)
        if okl.sum() < 5 or okr.sum() < 5:
            continue
        dl, dr = d[okl, la] - d[okl, lb], d[okr, ra] - d[okr, rb]
        if not use_z:
            dl, dr = dl[:, :2], dr[:, :2]
        ll, lr = np.median(np.linalg.norm(dl, axis=-1)), np.median(np.linalg.norm(dr, axis=-1))
        if ll > 1e-9 and lr > 1e-9:
            out.append(abs(np.log(ll / lr)))
    return out


def _smooth_z(d, conf, sigma):
    from .data import masked_gaussian

    d = d.copy()
    mask = np.stack([_det(conf, i) for i in range(543)], axis=1)
    d[:, :543, 2] = masked_gaussian(d[:, :543, 2], mask, sigma)
    return d


def load(files):
    out = []
    for f in files:
        p = Pose.from_file(str(f))
        out.append((np.asarray(p.body.data.data)[:, 0], p.body.confidence[:, 0],
                    float(p.header.dimensions.width), float(p.header.dimensions.height)))
    return out


def fit_alphas(clips):
    best = {}
    for name, bones, key in (("body", ARM, "alpha_body"), ("hand", HANDS, "alpha_hand")):
        scores = {}
        for a in ALPHA_GRID:
            cvs = []
            for data, conf, w, h in clips:
                kw = {"alpha_body": a, "alpha_hand": 1.0} if name == "body" else {"alpha_body": 0.3, "alpha_hand": a}
                d = reconstruct(data, conf, w, h, "calibrated", **kw)
                if name == "hand":  # hand rigidity is independent of the anchor; use relative depth
                    d = d.copy()
                cvs += _cvs(d, conf, bones)
            scores[a] = float(np.median(cvs))
        best[key] = min(scores, key=scores.get)
    return best


def score(clips, mode, sigma: float = 0.0, **kw):
    arm, hand, hf, span, asym = [], [], [], [], []
    for data, conf, w, h in clips:
        if mode == "2d":
            d = reconstruct(data, conf, w, h, "scaled")
            arm += _cvs(d, conf, ARM, use_z=False)
            hand += _cvs(d, conf, HANDS, use_z=False)
            asym += _asym(d, conf, use_z=False)
            continue
        d = reconstruct(data, conf, w, h, mode, **kw)
        if sigma:
            d = _smooth_z(d, conf, sigma)
        arm += _cvs(d, conf, ARM)
        hand += _cvs(d, conf, HANDS)
        asym += _asym(d, conf)
        a, b = _wrist_stats(d, conf)
        hf += a
        span += b
    med = lambda v: float(np.median(v)) if v else None  # noqa: E731
    return {"arm_cv": med(arm), "hand_cv": med(hand), "wrist_z_hf": med(hf), "wrist_depth_span_sw": med(span),
            "lr_asymmetry": med(asym)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pose_dir")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    files = sorted(Path(a.pose_dir).rglob("*.pose"))
    halves = [load(files[0::2]), load(files[1::2])]
    result = {"files": len(files), "folds": []}
    for k in (0, 1):
        fit_on, test_on = halves[k], halves[1 - k]
        alphas = fit_alphas(fit_on)
        fold = {"alphas_fitted_on_other_half": alphas,
                "2d": score(test_on, "2d"),
                "scaled": score(test_on, "scaled"),
                "calibrated": score(test_on, "calibrated", **alphas),
                "world": score(test_on, "world", alpha_hand=alphas["alpha_hand"])}
        for sigma in (1.0, 2.0, 4.0):
            fold[f"world_sz{sigma:g}"] = score(test_on, "world", sigma=sigma, alpha_hand=alphas["alpha_hand"])
        result["folds"].append(fold)
        print(json.dumps(fold))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
