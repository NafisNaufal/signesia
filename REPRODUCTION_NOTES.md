# Reproduction Notes

This file records environment and scientific deviations from
`docs/Skripsi.pdf`. It must be updated whenever an implementation choice is
made that is not explicit in the thesis.

## Environment

- Target in thesis: Python 3.10 and MediaPipe legacy/classic 0.10.21
  (`Skripsi.pdf`, pp. 6, 37).
- This machine: Apple Silicon (`arm64`), system Python 3.14.7, no conda
  executable available.
- Selected runtime: uv-managed CPython 3.10.20 already available on the
  machine. This is an environment-management deviation only; the Python
  language target remains 3.10.
- Verified dependency set through `uv run`: MediaPipe 0.10.21, OpenCV 4.11.0,
  NumPy 1.26.4, and SciPy 1.15.3 import successfully under CPython 3.10.20.

## Stage 1 implementation notes

- MediaPipe 0.10.21 exposes the result fields as lower-case attributes
  (`pose_landmarks`, `face_landmarks`, `left_hand_landmarks`,
  `right_hand_landmarks`, and `pose_world_landmarks`). The thesis listings use
  an older/capitalized presentation, so the reproduction uses the installed
  API names while preserving the thesis component order and counts.
- The first real-video gate was run on `data/videos/a.mp4`: 35 input frames at
  30 fps produced 35 frames of shape `(35, 1, 576, 3)` and confidence shape
  `(35, 1, 576)`. No whole component was missing in that clip.

## Stage 2 implementation notes

- The reduction uses the literal 128 face indices listed in Tabel 5.30 and
  therefore produces `8 + 128 + 21 + 21 = 178` points. The thesis prose that
  calls the same list 110 points remains an unresolved source contradiction;
  no indices were removed to force the prose count.
- The real `a.mp4` reduction preserved 35 frames and 30 fps, and produced
  `(35, 1, 178, 3)` with confidence shape `(35, 1, 178)`. No interpolation or
  normalization was applied at this stage.

## Stage 3 implementation notes

- The interpolation implementation was checked against the upstream
  `pose-format` `NumPyPoseBody.interpolate` source for randomized arrays and
  matched its coordinates and interpolated confidence values numerically.
- The real reduced `a.mp4` sequence preserved 35 frames and 30 fps under the
  thesis default `new_fps=pose.body.fps`. Synthetic tests cover internal and
  boundary missing values; the clip itself has no zero-confidence component
  samples to fill.

## Stage 4 implementation notes

- The real `a.mp4` normalized sequence used the reduced-layout shoulder
  indices right=`1` and left=`0`. Its global center was
  `[991.0129464, 637.4825335, -0.2653048]`, mean shoulder distance was
  `541.3582764`, and the scale was `0.0018472055` for `scale_factor=1`.
- The normalized output preserved `(35, 1, 178, 3)`, confidence values, and
  30 fps. No zero-distance fallback was added because the thesis does not
  specify one.

## Stage 5 implementation notes

- The metric functions use strict `confidence > theta` with the thesis
  default `theta=0.5`, person zero, and the first two coordinate dimensions
  for kinematic metrics. Empty valid-pair/triple cases return the listed zero
  defaults.
- On the paired `a.pose` one-video gate, raw→processed values were CR
  `0.9652778 -> 0.9887640`, temporal consistency loss
  `217.3146707 -> 0.0019562`, mean velocity
  `4.0520788 -> 0.0142681`, and mean acceleration
  `2.7909612 -> 0.0091663`. These values are validation observations only.

## Dataset implementation notes

- Full raw extraction completed for all 1,033 videos: 81,566 total frames,
  1,033 successful files, 0 failures, and every raw coordinate shape had 576
  landmarks. Whole-component missing-frame totals were face 189, left hand
  9,478, pose 9, pose world 9, and right hand 4,772.
- Full processing with interpolation enabled completed for all 1,033 files:
  81,566 output frames, 178 landmarks per frame, 0 failures, and no frame
  count changes. The paired evaluator produced results/per_file.csv and
  results/summary.json.
- Dataset means were raw to processed CR 0.9567351 -> 0.9783967, temporal
  consistency loss 265.1256630 -> 0.0029552, mean velocity
  5.8460154 -> 0.0197583, and mean acceleration 4.3563792 -> 0.0152034.
  The reference comparison is in REPRODUCTION_DIFFERENCES.md; no parameter
  was tuned toward it.
- Resume checks skipped one valid raw output and all 1,033 valid processed
  outputs without regeneration.

## Scientific discrepancies already identified

1. The thesis alternates between 128 and 110 face-contour points in the
   reduction discussion. The literal list in Tabel 5.30 contains 128 unique
   indices and agrees with the stated 178-point target; the nearby prose says
   110. This is unresolved until the reduction stage is tested and reviewed.
2. The manual interpolation explanation describes a natural spline, while the
   implementation calls SciPy `interp1d(kind="cubic")`, documented as
   not-a-knot. The implementation listing is the baseline candidate.
3. The thesis describes pose-world coordinates as metric/hip-relative, while
   the listed `body_points()` implementation multiplies x/y by video width and
   height for both pose components.

No reported result is used as a parameter-fitting target.
