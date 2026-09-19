# BISINDO Skripsi Reproduction Plan

Status: specification frozen; all staged implementations and the 1,033-video
dataset run are complete. Measured differences are reported separately.

This plan treats `docs/Skripsi.pdf` as the authoritative source. Page numbers
below are the printed thesis page numbers; the PDF page index is 12 pages
ahead for the main text. Code/table references are retained because the thesis
contains implementation listings, not only methodological descriptions.

## 1. Source and current-workspace audit

Authoritative source found:

- `docs/Skripsi.pdf`, 171 PDF pages, titled *Pengembangan Dataset Video
  BISINDO Berbasis Skeleton Menggunakan MediaPipe Holistic untuk Mendukung
  Pengembangan Sistem Sign Language Production*.
- The workspace currently contains 1,033 `.mp4` files under `data/videos/`.
- `data/pose_original/`, `data/pose_processed/`, `src/`, and `tests/` are now
  present; generated pose data remains local and ignored by Git.

The high-level target is explicitly stated in the abstract and methodology:
1,033 BISINDO videos -> MediaPipe Holistic 0.10.21 -> 576 raw landmarks ->
178 retained landmarks -> cubic interpolation -> shoulder-based normalization
-> quantitative evaluation. (Skripsi.pdf, pp. 1-6, 32-38)

## 2. Requirement extraction

### 2.1 Input video requirements

Explicitly specified:

- Dataset scope: 1,033 isolated BISINDO vocabulary items, recorded by one
  native signer from the Akar Tuli Malang community. (pp. 6, 33-35)
- Recording minimum: 1920x1080 pixels, 30 fps, MP4, landscape orientation,
  consistent camera distance, solid-colour background, even lighting, and
  framing that captures the upper body through the entire head. (p. 34)
- Before extraction, videos are checked/selected against the protocol and may
  be edited by trimming excessive stillness at the beginning/end and speeding
  up videos that are too long, so each file represents one concise sign
  execution. (p. 39)
- Extraction accepts an `.mp4` path, opens it with `cv2.VideoCapture`, reads
  frames sequentially, and obtains width, height, and fps from OpenCV. (pp.
  40, 62-64; Tabel 5.3)

Not specified: a hard validation policy for resolution, fps, codec, duration,
orientation, or the exact meaning of “too long”. The implementation listing
does not reject those conditions; it only opens the supplied path and records
the metadata.

### 2.2 Software and library versions

Explicitly specified:

- Python 3.10. (p. 37, Tabel 3.2)
- `mediapipe==0.10.21`, legacy/classic Solutions. (pp. 6, 37)
- OpenCV, NumPy, Pandas for the extraction/analysis environment. (p. 33)
- SciPy is required by the interpolation implementation via
  `scipy.interpolate.interp1d`. (pp. 24, 95)
- `argparse`, `pathlib`, `logging`, and `tqdm` appear in the implementation
  listings, but their package/runtime versions are not specified. (pp. 60-61,
  69, 91, 103, 113)

Environment decision: use Python 3.10 as the thesis target unless a later
compatibility check demonstrates that the target cannot run on this Apple
Silicon machine. Any compatibility deviation must be recorded in
`REPRODUCTION_NOTES.md`; it must not change the scientific algorithm.

### 2.3 Raw MediaPipe configuration

The extraction implementation uses the following flow:

1. `cv2.VideoCapture(input_path)`.
2. `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` for every successfully read
   frame.
3. `mp_holistic.Holistic(**additional_holistic_config)`.
4. `holistic.process(frame)` in frame order.
5. Collect pose, face, left hand, right hand, and pose-world outputs; close
   Holistic in `finally`.

(Skripsi.pdf, pp. 40-42, 62-72; Tabel 5.3, 5.5, 5.11, 5.13)

The code defaults and constructor defaults are:

| Parameter | Target value | Evidence |
|---|---:|---|
| `static_image_mode` | `False` | Tabel 5.11-5.12, p. 70 |
| `model_complexity` | `1` | Tabel 5.3, p. 62; Tabel 5.15, p. 73 |
| `smooth_landmarks` | `True` | Tabel 5.15, p. 73 |
| `enable_segmentation` | `False` | Tabel 5.15, p. 73 |
| `smooth_segmentation` | `True` | Tabel 5.15, p. 73 |
| `refine_face_landmarks` | `False` / absent from additional config | Tabel 5.7-5.8, pp. 65-67; Tabel 5.15, p. 73 |
| `min_detection_confidence` | `0.5` | Tabel 5.15-5.16, pp. 73-74 |
| `min_tracking_confidence` | `0.5` | Tabel 5.15-5.16, pp. 73-74 |

`static_image_mode=False` enables tracking across frames. If
`refine_face_landmarks=True`, the implementation creates 478 face points, so
that option is incompatible with the 576-point reproduction target and must
remain disabled. The CLI allows extra configuration to be supplied as comma
separated `key=value` pairs; the thesis does not specify a production policy
for rejecting overrides that change the target shape. (pp. 60-61, 65-67)

The design chapter describes pose ROI reuse, hand ROI generation conditioned
on wrist visibility, and face processing while pose is available. The actual
graph internals are delegated to MediaPipe; the reproduction must call the
version-pinned Holistic class rather than reimplementing those graph stages.
(pp. 41-42, 75-84)

### 2.4 Exact raw 576-landmark definition and ordering

The thesis defines five components, concatenated in this exact order:

| Raw range | Component | Count | Coordinate/confidence behavior |
|---:|---|---:|---|
| 0-32 | `POSE_LANDMARK` | 33 | x/y multiplied by video width/height; z retained; confidence = per-point `visibility` |
| 33-500 | `FACE_LANDMARKS` | 468 | x/y multiplied by width/height; z retained; confidence = 1 for the detected component, otherwise 0 for all 468 |
| 501-521 | `LEFT_HAND_LANDMARKS` | 21 | same binary component confidence behavior |
| 522-542 | `RIGHT_HAND_LANDMARKS` | 21 | same binary component confidence behavior |
| 543-575 | `POSE_WORLD_LANDMARKS` | 33 | collected with `body_points`; confidence = per-point `visibility` |

Total: `33 + 468 + 21 + 21 + 33 = 576` points per frame.
(Skripsi.pdf, pp. 34, 41-42, 53, 66-72; Tabel 5.8, 5.9, 5.11-5.14; p. 118,
Tabel 6.1)

The frame arrays are described as:

- coordinate data shape `(frames, persons, points, dims)`, with one person and
  three coordinate dimensions (`X`, `Y`, `Z`);
- confidence shape `(frames, persons, points)`;
- after `np.expand_dims(..., axis=1)`, the extraction shape is
  `(T, 1, 576, 3)` plus `(T, 1, 576)` confidence;
- Kinect depth is optional but not used in this thesis (`XYZC`, not `XYZKC`).

(Skripsi.pdf, pp. 65, 70-72)

### 2.5 `.pose` binary structure

The thesis describes the following write order:

1. Header version as a 4-byte float, value `0.2`.
2. Video dimensions: width, height, depth as unsigned shorts.
3. Number of components as an unsigned short; the raw holistic header has
   five components.
4. For each component: length-prefixed component name, length-prefixed point
   format, point/limb/colour counts as three unsigned shorts, point names,
   limb index pairs as unsigned shorts, and RGB colour triples as unsigned
   shorts.
5. Body fps as a 4-byte float, frame count as a 4-byte unsigned integer, and
   person count as a 2-byte unsigned short (`1` in this pipeline).
6. Coordinate array bytes as `float32`, followed by confidence array bytes as
   `float32`.

`Pose.write()` requires a four-dimensional body array and checks that header
and body dimensions agree before writing. The body writer unpacks
`(frames, people, points, dims)` and rejects more than `2^32 - 1` frames.
(Skripsi.pdf, pp. 84-87, 100-101; Tabel 5.24-5.27, 5.38-5.39)

Important representation note: the code writes coordinates and confidence as
separate streams even though the header point format is shown as `XYZC`.
The reproduction must preserve the existing `.pose` library contract rather
than invent a new container layout. The thesis prose also describes
`POSE_WORLD_LANDMARKS` as metric coordinates relative to the hip, while the
listed `body_points()` implementation multiplies x and y by `width`/`height`
for both body components. This is recorded as an implementation discrepancy,
not silently resolved here.

### 2.6 Exact 576 -> 178 reduction

The retained component order is:

1. `POSE_LANDMARK`: eight points.
2. `FACE_LANDMARKS`: the explicit face-contour index list below.
3. `LEFT_HAND_LANDMARKS`: all 21 points.
4. `RIGHT_HAND_LANDMARKS`: all 21 points.

`POSE_WORLD_LANDMARKS` is removed completely. (Skripsi.pdf, pp. 53-55,
89-91, 122-124)

Retained body landmarks, both names and original MediaPipe indices:

| Original pose index | Name |
|---:|---|
| 11 | `LEFT_SHOULDER` |
| 12 | `RIGHT_SHOULDER` |
| 13 | `LEFT_ELBOW` |
| 14 | `RIGHT_ELBOW` |
| 15 | `LEFT_WRIST` |
| 16 | `RIGHT_WRIST` |
| 23 | `LEFT_HIP` |
| 24 | `RIGHT_HIP` |

The implementation obtains this subset by excluding any body point whose
name contains one of these strings:

```text
EAR, NOSE, MOUTH, EYE, THUMB, PINKY, INDEX,
KNEE, ANKLE, HEEL, FOOT_INDEX
```

The explicit face list in Tabel 5.30 is:

```text
0, 7, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55,
58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93,
95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148,
149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163,
172, 173, 176, 178, 181, 185, 191, 234, 246, 249, 251, 263, 267,
269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297,
300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380,
381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402,
405, 409, 415, 454, 466
```

This literal contains 128 unique indices. It is the frozen candidate mapping
for Stage 2 because the list itself, the design chapter, and the reported
processed shape all support 128 face points. The thesis contains an internal
wording conflict: Tabel 4.24 and the high-level pipeline say 128, while the
description of Tabel 5.30-5.31 calls the list “110” and says the output is
8 + 110 + 21 + 21. That conflict must be recorded in
`REPRODUCTION_NOTES.md`; the implementation must not replace the literal list
with a newly recomputed set without an explicit decision. (Skripsi.pdf, pp.
54-55, 89-91, 123-124)

### 2.7 Missing-landmark representation and confidence handling

Explicit behavior:

- If pose or pose-world is absent, `body_points()` returns zero coordinates
  and a zero confidence vector of the requested size.
- If face or either hand component is absent, `component_points()` returns
  zero coordinates and a zero confidence vector.
- If face or a hand component exists, every point in that component receives
  confidence `1.0`; no per-point confidence is available for those components.
- Pose and pose-world confidence is each point's `visibility` value.
- The body constructor masks points whose confidence is exactly zero.
- Evaluation considers a point detected only when `confidence > theta`, with
  default `theta = 0.5` (strict inequality).

(Skripsi.pdf, pp. 22, 70-72, 104-113; Tabel 5.13-5.14, 5.44-5.53)

This means a missing coordinate is physically stored as zero but must be
excluded through the confidence mask. Face/hand masking is component-level,
not individual-landmark-level. (pp. 6, 128-129)

### 2.8 Cubic interpolation and fallback behavior

The processing CLI has an opt-in `--interpolate` flag. When enabled, the
implementation calls `pose.body.interpolate(new_fps=pose.body.fps)`, so the
default processing path preserves the original frame count and fps while
filling missing coordinates. (Skripsi.pdf, pp. 91-93)

The listed algorithm is:

1. Use normalized time `steps = linspace(0, 1, T)` and
   `new_steps = linspace(0, 1, round(T * new_fps / fps))`.
2. For each person and landmark independently, mask `confidence == 0` and
   retain only valid time/value pairs.
3. With more than three valid observations and `kind='cubic'`, call
   `scipy.interpolate.interp1d(..., kind='cubic', axis=0)`.
4. With exactly three valid observations, fall back to `kind='quadratic'`.
5. With exactly two valid observations, use `kind='linear'`.
6. With one valid observation, the listed code returns that single value via a
   constant function; with zero valid observations, it returns an all-zero
   array.
7. Do not extrapolate: target samples before the first valid observation or
   after the last valid observation remain zero. Only the overlapping target
   range is interpolated.
8. Reassemble data as `(frames, persons, points, dims)` and retain the
   confidence stream.

(Skripsi.pdf, pp. 55-57, 91-96; Tabel 4.25, 5.32-5.35)

The thesis has another interpolation wording conflict. The manual derivation
describes a natural spline (`S''` zero at both boundaries), but the actual
implementation calls SciPy `interp1d(kind='cubic')`, whose stated boundary
behavior is not-a-knot. The code path is the reproduction target; this must be
reported as a deviation from the manual explanation. The exact behavior for a
single valid observation and for a one-frame sequence also needs a regression
test because the listing contains special cases (`lambda` constant output and
`ValueError` for one frame) that are not fully explained in prose.

### 2.9 Coordinate normalization

The implementation calls `Pose.normalize(info=None, scale_factor=1)` after
reduction and optional interpolation. For the holistic format, the reference
points are `RIGHT_SHOULDER` and `LEFT_SHOULDER` in `POSE_LANDMARK`.
(Skripsi.pdf, pp. 57-59, 97-101; Tabel 4.28-4.30, 5.36-5.37)

Let `R(t,p)` and `L(t,p)` be the right/left shoulder vectors:

```text
c = mean over all (t,p) of (R(t,p) + L(t,p)) / 2
L_centered_i(t,p) = L_i(t,p) - c
d(t,p) = ||R(t,p) - L(t,p)||_2
d_bar = mean over all (t,p) of d(t,p)
s = scale_factor / d_bar       (scale_factor = 1 by default)
L_final_i(t,p) = L_centered_i(t,p) * s
```

The center is one global vector across all frames and people, not a separate
per-frame center. The distance is computed over the coordinate dimension by
`distance_batch`; the manual example uses XYZ with z=0. Missing shoulder
coordinates are not separately excluded by the listed normalization code, so
the exact interaction between masked/zero shoulders and normalization must be
tested and documented rather than repaired. A zero mean shoulder distance has
no explicit fallback in the thesis code.

### 2.10 Completeness Rate

For confidence array shape `(T, P, N)`, the implementation evaluates person
zero only:

```text
CR = mean_t( count_i(confidence[t, 0, i] > theta) / N )
```

Default `theta = 0.5`. If `T == 0` or `N == 0`, the implementation returns
`0.0`. Component CR is calculated by slicing the confidence array according
to the component point counts in the header. (Skripsi.pdf, pp. 27, 104-106;
Tabel 5.44-5.45)

### 2.11 Temporal Consistency Loss

For `data` shape `(T, N, D)` and confidence shape `(T, N)`:

```text
Omega_1 = {(i,t): c[i,t] > theta and c[i,t+1] > theta}
L_TC = (1 / |Omega_1|) * sum_(i,t in Omega_1)
       sum_d (data[t+1,i,d] - data[t,i,d])^2
```

The code returns `0.0` for fewer than two frames or no valid pairs. It computes
the difference on the data array, masks with `Omega_1`, and divides by the
number of valid pairs. (Skripsi.pdf, pp. 28-29, 106-107; Tabel 5.46-5.47)

### 2.12 Velocity

The first-order difference is:

```text
Delta L_i(t) = L_i(t+1) - L_i(t)
Mean Velocity = (1 / |Omega_1|) * sum_(i,t in Omega_1) ||Delta L_i(t)||_2
```

The implementation returns mean, standard deviation, maximum,
per-landmark mean, and the number of valid pairs. It uses the same strict
confidence mask `Omega_1` as `L_TC`, and returns a zero-valued result when
there are fewer than two frames or no valid pair. No fps division is applied;
the reported unit is coordinate units per frame. (Skripsi.pdf, pp. 29, 107-109;
Tabel 5.48-5.49)

### 2.13 Acceleration / jitter

The second-order difference is:

```text
Delta^2 L_i(t) = L_i(t+2) - 2*L_i(t+1) + L_i(t)
Omega_2 = {(i,t): c[i,t] > theta and c[i,t+1] > theta
                   and c[i,t+2] > theta}
Mean Acceleration = (1 / |Omega_2|) * sum_(i,t in Omega_2)
                    ||Delta^2 L_i(t)||_2
```

The implementation returns mean, standard deviation, maximum, 95th
percentile, per-landmark mean, the `jitteriest_landmark_idx` selected by
`argmax`, and the number of valid triples. It returns zeros for sequences
shorter than three frames or with no valid triple. No fps-squared division is
applied; the reported unit is coordinate units per frame squared. (Skripsi.pdf,
pp. 29-30, 109-111; Tabel 5.50-5.51)

Evaluation uses only the first two coordinate dimensions (`data[..., :2]`) and
fills masked coordinate values with zero before applying the confidence masks.
Thus all four metrics use 2D image-plane coordinates, despite the `.pose`
body retaining XYZ coordinates. (Skripsi.pdf, pp. 111-113; Tabel 5.52-5.53)

### 2.14 CLI interfaces

Extraction entry point:

```text
video_to_pose -i INPUT_VIDEO -o OUTPUT_POSE
video_to_pose -i INPUT_VIDEO -o OUTPUT_POSE \
  --format mediapipe \
  --additional-config model_complexity=1,smooth_landmarks=true
```

The thesis requires `-i` and `-o`; `--format` accepts `mediapipe` and defaults
to it; `--additional-config` is optional and parsed as comma-separated
`key=value` pairs. (Skripsi.pdf, pp. 60-61; Tabel 5.1-5.2)

Processing entry point:

```text
process_poses.py INPUT_DIR OUTPUT_DIR [--interpolate]
```

The exact positional argument declarations for `process_poses.py` are not
shown in the thesis excerpt, but the listed `process_one()` contract preserves
the input filename, skips an existing output, catches/logs per-file failures,
and runs reduction -> optional interpolation -> normalization -> write.
(Skripsi.pdf, pp. 91-93; Tabel 5.32-5.33)

Evaluation entry point and modes:

```text
evaluate.py --file FILE.pose [--theta 0.5]
evaluate.py --dir POSE_DIR [--output OUTPUT_DIR] [--theta 0.5]
evaluate.py --original ORIGINAL_DIR --processed PROCESSED_DIR \
  --output OUTPUT_DIR [--theta 0.5]
```

The comparison mode requires `--output`. The single-directory mode optionally
writes JSON; the exact filenames and summary schema are not shown in the
thesis. Files are sorted alphabetically, paired by filename stem, and
unpaired files are reported. (Skripsi.pdf, pp. 102-117; Tabel 5.40-5.57)

### 2.15 Expected outputs and reported numerical results

Per-stage expected shapes and artifacts:

- Raw extraction: one binary `.pose` per input video, one frame record per
  successfully read video frame, 576 points, one person, fps/metadata in the
  header/body.
- Reduction: 178 points in the order body, face contour, left hand, right hand.
- Processing: same frame count/fps when interpolation is run with
  `new_fps=pose.body.fps`; coordinates centered/scaled by shoulders.
- Evaluation: per-file CR, per-component CR, `L_TC`, velocity statistics,
  acceleration/jitter statistics, valid-pair/triple diagnostics, and a paired
  original-versus-processed comparison.

Reported full-dataset targets (validation references, never constants to tune
toward):

| Metric | Original mean | Processed mean | Reported change | Source |
|---|---:|---:|---:|---|
| Overall CR | 0.9568 | 0.9779 | +0.0211 | p. 124, Tabel 6.6 |
| Pose CR | 0.6948 | 0.7537 | +0.0589 | p. 124, Tabel 6.6 |
| Face CR | 0.9978 | 0.9999 | +0.0021 | p. 124, Tabel 6.6 |
| Left-hand CR | 0.8790 | 0.9346 | +0.0556 | p. 124, Tabel 6.6 |
| Right-hand CR | 0.9438 | 0.9726 | +0.0288 | p. 124, Tabel 6.6 |
| `L_TC` | `2.679 x 10^2` | `3.028 x 10^-3` | reported -100% | pp. 121, 127-128; Tabel 6.3, 6.9 |
| Mean velocity | 5.8659 | 0.0198 | -99.66% | p. 127, Tabel 6.9 |
| Mean acceleration | 4.3794 | 0.0152 | -99.65% | pp. 121, 127-128; Tabel 6.3, 6.9 |
| Acceleration P95 | 14.2037 | 0.0715 | -99.50% | p. 128 |

Other reported full-dataset observations:

- All 1,033 files improved in `L_TC`, mean velocity, and mean acceleration.
- 952/1,033 files (92.16%) improved in CR; 81 files (7.84%) decreased in CR
  after the change in component weighting caused by reduction. (pp. 127-130,
  Tabel 6.10)
- Original jitteriest physical landmark: `RIGHT_MIDDLE_FINGER_TIP`, raw
  layout index 534; processed layout index 169. (pp. 121, 128)

The thesis does not provide a complete authoritative JSON/CSV schema for the
dataset summary writer. `evaluate_pose_file()` does specify the per-file
fields, including filename, frame count, fps, landmark count, CR fields,
`L_TC`, velocity fields, acceleration fields, and valid pair/triple counts;
the implementation should preserve those names when the evaluation stage is
implemented. (Skripsi.pdf, pp. 111-113; Tabel 5.52-5.53)

## 3. Explicitly specified vs inferred vs ambiguous

### Explicitly specified by the thesis

- Python 3.10 and MediaPipe legacy/classic 0.10.21.
- Video protocol and the 1,033-file scope.
- BGR -> RGB frame processing using `cv2.VideoCapture`.
- Raw five-component order and 576-point shape.
- `XYZC` header contract, one person, fps/frame/person metadata, coordinate
  and confidence float32 streams.
- Retained body names/indices, all 21 points per hand, and the literal face
  index list in Tabel 5.30.
- Zero-valued missing representation and component/per-landmark confidence
  rules.
- `--interpolate` flow, cubic/quadratic/linear/constant/zero cases, boundary
  zero fill, and same-fps default.
- Global shoulder midpoint centering, mean shoulder distance scaling, and
  default target scale 1.
- CR, `L_TC`, velocity, and acceleration equations plus their confidence
  masks and empty-input behavior.
- CLI argument names and the reported full-dataset validation numbers.

### Inferred from implementation listings

- The raw component index ranges in the table above.
- The reduced component order, because `get_components()` receives the
  retained header component list in header order.
- Evaluation's use of person zero and 2D coordinates, because those are
  explicit array slices in Tabel 5.44 and 5.52.
- The literal face list contains 128 unique entries; this is counted from the
  code listing and agrees with the declared target, despite nearby prose that
  says 110.
- The `.pose` binary field widths and write order, from Tabel 5.26.

### Ambiguous, contradictory, or not specified

- The face reduction narrative alternates between 128 and 110 points. The
  explicit 128-entry code list and the 178-point target will be preserved and
  the contradiction recorded before implementation.
- The manual chapter says natural cubic-spline boundary conditions, while the
  implementation calls SciPy `interp1d(kind='cubic')`, documented in the
  thesis as not-a-knot. The code path is the baseline candidate.
- The prose describes pose-world x/y as metric coordinates, while the listed
  `body_points()` function scales x/y by frame width/height for both body
  components.
- The exact `process_poses.py` parser declaration and exact output filenames/
  summary JSON schema are not shown.
- Dependency versions other than Python and MediaPipe are not specified.
- The one-valid-point interpolation output shape and one-frame handling need
  executable regression tests against the listed code.
- The behavior of normalization when reference shoulders are zero/masked or
  the mean shoulder distance is zero has no explicit fallback.
- The thesis does not define a dataset-level extraction CLI, resume manifest,
  or failure-log schema beyond the per-file processing/evaluation patterns.

Every item in this section must be carried into `REPRODUCTION_NOTES.md` when
implementation begins. None may be “fixed” by tuning results toward the
reported numbers.

## 4. Stage gates after plan review

The next work should be performed only after this plan is reviewed:

1. Environment only: create the isolated Python 3.10 environment, pin
   dependencies after compatibility checks, create package/test scaffolding,
   and verify imports. Do not implement extraction.
2. Raw extraction only: implement one-video extraction and `.pose` writing;
   validate frame count, 576-point shape, metadata, confidence, and missing
   component counts on one video.
3. Raw visual inspection: render/overlay a raw `.pose` sequence and inspect
   hands, face, shoulders, and missing frames without changing extraction.
4. Reduction only: implement and test the exact 576 -> 178 mapping, including
   the face-list discrepancy.
5. Interpolation only: implement and test all valid-count and boundary cases
   against the listed SciPy behavior.
6. Normalization only: test the global shoulder centering/scaling transform on
   the manual example, then run one real sequence.
7. Evaluation only: unit-test all four metric families and evaluate one paired
   original/processed sequence.
8. Dataset runner: only after one-video validation, process all 1,033 files in
   deterministic order with resume/skip/failure logging, then produce paired
   results and a separate difference report.

Stages 1 and 2 have passed their one-video gates on `data/videos/a.mp4`:
raw extraction produced 35 frames with shape `(35, 1, 576, 3)`, and the
literal reduction produced `(35, 1, 178, 3)` with confidence shape
`(35, 1, 178)`. Raw and reduced overlays were inspected; interpolation and
shoulder normalization have now passed their one-video and synthetic gates.
Evaluation and dataset gates have passed: all 1,033 raw files and all 1,033
processed files were generated, paired, and evaluated.
