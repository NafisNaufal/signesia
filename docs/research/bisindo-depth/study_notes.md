# BISINDO depth restoration and low-resource sign recognition: study notes

No publication venue is targeted. This file records the study design, constraints and results.
Code: `research/bisindo-depth` (package `bisindo_depth`). Supersedes `docs/research/icmr2027/` (too ambitious; required new data collection).

## Constraints (from user)
- No new data collection or own data release; external public data allowed. The thesis corpus may be used (user confirmed); attribute the corpus to Akmal et al. (2026, IEEE CSPA) **and cite the thesis (Afkaar, 2026) for the methods it introduced** (576→178 reduction, spline interpolation + fallback, shoulder normalization, CR). Note: that paper reports 1,020 clips; we use 1,033 — state the actual count.
- Authors: user + supervisors (who supervised the thesis).
- Compute: RTX 3060 (SSH, Claude can run jobs) + A100 (JupyterLab, user runs manually).

## Study: low-resource BISINDO sign recognition — dictionary vs. cross-lingual pretraining
**Target data**: WL-BISINDO (Kindy et al., 2025; 32 glosses × 5 Banten signers × 10 reps; CC BY-NC 4.0), evaluated **signer-independent (4 held-out signers; see the 2026-10-03 WL-BISINDO update)**.
**Pretraining sources**: (a) none; (b) the 1,033-gloss single-signer BISINDO dictionary (Malang; 1 clip/gloss); (c) public ASL poses (OpenHands MediaPipe poses for WLASL; ASL Citizen if time allows, 42.8 GB video); (d) b + c.

- **RQ1** — Does an in-language but tiny (1 signer, 1 clip/gloss) dictionary transfer better than a large out-of-language corpus, and are they complementary? Diagnostic: gains on the **19 glosses shared** with the dictionary vs. the 13 unshared (regional-variant caveat: Malang vs. Banten).
- **RQ2** — Which pose pipeline choices matter downstream: landmark set (576 → 178 / 27-kp OpenHands layout), cubic-spline interpolation, shoulder normalization, estimator (MediaPipe 0.10.21 vs. RTMPose)?
- **RQ3** — Do clip-level no-reference quality metrics (completeness, temporal consistency, jitter) predict recognition errors? (Present as general no-reference metrics; do not claim the formulation.)

Models: one small pose transformer (SPOTER-style) and one ST-GCN-style baseline; report mean ± std over folds, paired tests across arms.

## Design decisions (2026-10-02/03)
- RQ1 is controlled: a size-matched ASL arm (1,033 clips, 1/gloss); the same masked-pose self-supervised objective for all sources; re-extraction of the matched ASL subset with MediaPipe 0.10.21 on a shared keypoint subset; learning curves (k = 1/2/5/10); ≥3 seeds; RQ2 trimmed to interpolation on/off + MediaPipe vs. RTMPose.
- Light method contribution: two-stage pretraining (foreign SSL → continued SSL on the BISINDO dictionary), with P0–P4 as its controlled analysis; add ≥1 public pretrained sign encoder (SignRep / SHuBERT / Logos, if checkpoints allow) as a reference arm. Position against Logos (EMNLP 2025) and Artiaga et al. (EMNLP-F 2025).

## Risks
- Novelty vs. Icelandic ISLR transfer study (Ingimundarson et al., 2026 preprint) → differentiate via the in-language dictionary arm and the pipeline/quality-metric analysis.
- Regional variation (Malang dictionary vs. Banten target) can suppress dictionary transfer; report it as a finding, not a failure.

## Prior art found (2026-10-02)
| Check | Finding | Source |
|---|---|---|
| Headroom on target data | WL-BISINDO signer-independent top-1 per held-out signer: SPOTER 84.8 / 84.3 / **48.1** / 75.6 %; Siformer 91.0 / 81.9 / **49.7** / 78.4 %. Only 4 SI folds reported. **No ceiling effect; large per-signer variance.** | Kindy et al. (2025), via search summary of the paper's results table **[re-read in full text]** |
| Prior BISINDO transfer work | Found only image-based CNN transfer (ImageNet backbones) on alphabet/hand-sign images. **No pose-based cross-lingual transfer study for BISINDO found.** | Web search; BINUS EMACS study; IEEE 10468194 |
| Closest prior art, RQ1 | Kindiroglu, Kara, Ozdemir & Akarun (2024), *Transfer learning for cross-dataset ISLR in under-resourced datasets*, **IEEE FG 2024**. Ingimundarson et al. (2026, arXiv): ASL→Icelandic, +14–24 pp. De Coster et al. (2023, arXiv): cross-lingual pose embeddings. OpenHands (Selvaraj et al., ACL 2022): multilingual pose pretraining. Artiaga et al. (2026, arXiv 2608.16804): cross-SL domain adaptation (RGB). | FG 2024 via OpenAlex DOI 10.1109/FG59268.2024.10582029; arXiv |
| Closest prior art, RQ2 | Roh et al. (2024), *Preprocessing MediaPipe keypoints with keypoint reconstruction and anchors for ISLR*, LREC-COLING 2024 sign-lang workshop: +6.05 pp on WLASL from normalization + interpolation of missing hands. | ACL Anthology 2024.signlang-1.36 |
| Closest prior art, RQ3 | O'Brien et al. (2026, LREC-WS): missing hand keypoints ↔ lower translation scores (SLT, not ISLR). | ACL Anthology 2026.signlang-1.39 |
| Self-supervised sign pretraining | SignRep (Wong, Camgoz & Bowden, ICCV 2025): skeleton-prior MAE, SOTA on WLASL / ASL Citizen; SHuBERT (ACL 2025). | CVF Open Access; ACL Anthology |
| What the CSPA paper covers | Akmal et al. (2026) describe a **1,020-clip** corpus, one native signer, MediaPipe vs RTMPose, MPJPE/PCK/temporal metrics. It does **not** describe the 576→178 reduction, cubic-spline interpolation with fallback, shoulder-width normalization, or Completeness Rate (full-text grep of `docs/lit-review/…CSPA…pdf`). | local PDF |

## Update 2026-10-03 — WL-BISINDO structure (verified on the downloaded data)
Signer 0 covers only labels 0–11 (120 clips); signers 1–2 have 420 clips (some glosses have 15 samples), signers 3–4 have 320; every gloss has exactly 50 clips. The original paper therefore reports 4 signer-independent folds. **Our protocol: hold out signers 1–4 (4 folds), signer 0 always in training** — directly comparable to the published SPOTER/Siformer per-signer results.

## Update 2026-10-03 — depth (z-axis) becomes a second main contribution (RQ4)
Prompted by the supervisor ("the skeleton z axis performs badly"). Audit (`z_audit_results.json`, module `bisindo_depth.z_audit` (research/bisindo-depth), 1,033 dictionary clips, z in x units): z jitter relative to motion is 8.9x (upper body), 5.3x/4.9x (left/right hand), 1.4x (face) worse than x/y; second/first-difference energy ratio 1.8–2.1 for z vs 0.6–0.7 for x/y. The thesis metrics evaluate x,y only; extraction stores x,y in pixels but z raw, so after shoulder normalization hand z is ~11,000x smaller than x (lost); hand z is wrist-relative (wrist z ≡ 0); pose-world x,y were scaled by W,H.
Experiments: D0 2D · D1 3D as stored by thesis · D2 z rescaled to x units · D3 + depth anchoring (hand z = pose wrist z + relative hand z) · D4 D3 + masked-Gaussian smoothing of z (3 strengths) · D5 D3 + smoothing all axes (control) · D6 single-axis inputs (x / y / z). Run for P0 and the best pretrained arm, 4 folds x 3 seeds. Audit repeated on WL-BISINDO and ASL Citizen; per-landmark and speed-stratified; clip-level z noise vs errors.

## Update 2026-10-05 — depth on the 1,033-clip dictionary (label-free; user asked to focus here)
Modules `bisindo_depth.bone_consistency`, `bisindo_depth.depth_repair`, `bisindo_depth.depth_eval`; results in `research/bisindo-depth/results/{bone_consistency,depth_eval}_dictionary.json`.
- Bone-rigidity scale scan: image body z alpha* = 0.3 (inflated ~3x; at alpha=1 arm-bone CV is +34% vs 2D), pose-world z alpha* = 0.75 (world depth -42% arm CV), hand-relative z alpha* = 1.5 (-13/-14% hand CV).
- Split-half CV (alphas stable 0.3/1.5 in both folds): calibrated and world depth cut arm-bone CV 0.084 -> 0.062-0.064, hand 0.176 -> 0.147, L/R asymmetry 0.096 -> 0.080; world z is less noisy (HF 1.46 vs 1.84); masked Gaussian sigma=2 on world z -> HF 0.14 with no rigidity loss. Wrist depth span: raw 1.50 shoulder widths (implausible) -> 0.31-0.45.
- Recipe: world-landmark body depth + wrist-anchored hand depth (x1.5) + sigma-2 masked smoothing. New depth modes `calibrated`, `world` in features.py. Stage 6 (server, pending reachability): recognition on WL-BISINDO with D9/D10 (+ sz2), and alpha transfer check on WL-BISINDO.
- Server unreachable since 2026-10-04 evening (SSH resets at key exchange); stage 5 (P1/P2 pretraining) results not yet retrieved. RQ1 paused at the user's request to focus on z.

## Update 2026-10-05 — stage 5 (RQ1: P1 dictionary, P2 size-matched ASL), server back
Masked-pose pretraining on 1,033 clips (either language, 20k steps) gives no reliable gain over scratch: D0 k0 83.5 (scratch) vs 83.5 (P1) / 83.2 (P2); k1 67.1 vs 64.2 / 63.6 (P2 p=0.04 worse); k2/k5 +1 to +1.4 (n.s.). D8 inputs: k0 84.3 (scratch) vs 83.5 / 83.8; k1 70.8 vs 66.0 / 66.4. So small pretraining corpora do not help; RQ1 now hinges on P3 (full ASL, 40,154 clips), P4 (mixed) and P5 (two-stage), launched as stage 7 with a compute control P3c (same total steps, no dictionary). Stage 6 (repaired depth on recognition + alpha transfer) runs first.
ASL Citizen: full train split extracted (40,154 clips, 0 failed, 3.46M frames); caches built; videos deleted (47 GB) to get under the 200 GB soft quota (now 172 GB).

## Update 2026-10-05 — RQ3 result (quality metrics vs errors), `bisindo_depth.quality_vs_errors`
1,480 WL-BISINDO test clips (D0 scratch, 5 seeds; 208 "hard" clips with error >= 0.5). Pooled, every thesis metric seems predictive (completeness AUC 0.88, velocity 0.80, jitter 0.76), but this is confounded by signer identity: within signer, rho ~ 0 for temporal consistency (-0.01), velocity (0.00), jitter (0.03). Within the same signer AND sign (38 groups of ~10 repetitions): temporal consistency +0.04, velocity +0.05, jitter +0.09-0.10, depth noise -0.04 -> no predictive value. Completeness correlates POSITIVELY with errors (+0.19) and a missing left hand NEGATIVELY (-0.63, 14 groups): intermittent detection of the passive / frame-cut hand adds noise. Message: no-reference smoothness metrics (the thesis's evaluation) do not measure what matters for recognition; completeness is not quality. Files: results/rq3_*.

## Update 2026-10-05 — stage 6 recognition with repaired depth: RQ4 COMPLETE
Scratch, 4 held-out signers x 5 seeds. Repaired full depth (D9 calibrated / D10 world, +-sigma2 smoothing): k0 83.2-83.4 vs 2D 83.5 (n.s.; raw z 81.1), k1 62.7-62.9 vs 67.1 (-3.5, p<0.01; raw z 56.0), k2 71.5-71.8 vs 75.1 (-3.8), k5 79.5-80.0 vs 80.5 (n.s.). Smoothing has no effect on recognition. Hand-local depth D8 remains best (84.3, +0.8; k1 70.8, +3.7).
RQ4 conclusion: (1) thesis z lost / raw MediaPipe z inflated + noisy -> hurts recognition (up to -11 pts at k=1); (2) physical repair (world-landmark body depth + wrist-anchored hand depth x1.5 + sigma-2 smoothing) fixes geometry (rigidity, symmetry, plausibility; transfers across cameras) and removes the harm at full data, (3) but global body depth carries no extra discriminative information; hand-shape (local) depth is what helps recognition. Recommendation: repaired full 3D for SLP/avatars; hand-local depth for recognition.
