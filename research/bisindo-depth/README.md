# bisindo-depth

Research code next to the thesis reproduction package (`bisindo_reproduction`, repo root), which it reuses for pose I/O, landmark reduction and extraction. Two parts:

1. Audit and repair of the depth (z) channel in MediaPipe Holistic poses (`z_audit`, `depth_repair`, `bone_consistency`, `depth_eval`, `depth_report`, `export_repaired`).
2. Low-resource BISINDO sign recognition on WL-BISINDO: dictionary vs. cross-lingual (ASL Citizen) pose pretraining (`cache`, `data`, `features`, `model`, `train`, `grid`, `summarize`, `select_asl`, `extract_parallel`, `quality_vs_errors`). Stage scripts are in `scripts/stage*.sh`; results in `results/`.

Study design and results log: `docs/research/bisindo-depth/study_notes.md`.

# Part 1: depth (z) restoration

## The problem

MediaPipe Holistic returns x and y that are usable, but z is poor. Body, hands and face each estimate depth relative to a different reference (hips, wrist, head), in different units, so the parts of one skeleton sit at unrelated depths and z jitters from frame to frame. If x and y are stored in pixels and z is left in raw units, z ends up about a thousand times smaller than x and y after normalisation, which hides the problem from any metric that looks at x and y only.

## The repair

depth_repair.reconstruct works on the raw 576-point layout (33 pose, 468 face, 21 + 21 hands, 33 pose-world) and has three modes.

scaled: multiply z by the image width, which is MediaPipe's documented scale.

calibrated: body z times a body factor (0.3), hand z times a hand factor (1.5), hands anchored to the wrist and face anchored to the nose.

world: body depth from the metric pose-world landmarks, converted to pixels with a per-clip pixels-per-metre factor (median image shoulder width in pixels divided by median world shoulder width in metres). Hands are anchored to the wrist depth and the face to the nose depth. The extraction step stored world x and y multiplied by the frame width and height, and this is undone first.

An optional masked Gaussian smoothing (sigma 2 frames) is applied to z only, ignoring undetected points (data.masked_gaussian).

The body and hand factors were chosen as the values that make bone lengths most constant on the BISINDO dictionary. They are not calibrated against true depth.

## How it is checked

There is no ground truth depth, so the checks are about physical plausibility:

bone_consistency: a bone has constant length, so the variation of its 3D length within a clip (coefficient of variation) should go down when a correct z is added to x and y.

depth_eval: compares modes with a split-half protocol, so factors fitted on one half of the clips are scored on the other half. Also reports wrist depth noise, wrist depth span in shoulder widths, and left versus right bone asymmetry.

z_audit: per component and axis jitter statistics on the raw data.

depth_report: one CSV row per clip, with a flag when the repaired depth is still implausible or less rigid than 2D.

Results on the 1,033 dictionary clips (raw MediaPipe z versus repaired world mode with smoothing):

clips with implausible wrist depth span: 92 percent to 0 percent
high frequency jitter ratio of wrist z: 1.84 to 0.14
arm bone variation: 0.084 to 0.060
hand bone variation: 0.176 to 0.144
left versus right asymmetry: 0.096 to 0.082
99 clips are still flagged, the worst being the clip "timur"

These are geometry results. In the sign recognition study (part 2, stage 6), the hand-local depth feature helped a little (+0.8 points on the full data, +3.7 with one example per sign), while the fully repaired depth gave no recognition gain and raw z hurt. So the repair is mainly useful for geometry and avatars, and a simpler hand-relative depth is what helped recognition.

## Usage

Run from `research/bisindo-depth`:

    uv sync --extra test
    uv run pytest

    uv run python -m bisindo_depth.depth_report POSE_DIR --csv report.csv
    uv run python -m bisindo_depth.bone_consistency POSE_DIR --out bone_consistency.json
    uv run python -m bisindo_depth.depth_eval POSE_DIR --out depth_eval.json
    uv run python -m bisindo_depth.z_audit POSE_DIR --out audit.json --clips clips.csv

In code:

    from bisindo_reproduction.pose_io import Pose
    from bisindo_depth.depth_repair import reconstruct

    pose = Pose.from_file("clip.pose")
    data = pose.body.data.data[:, 0]
    conf = pose.body.confidence[:, 0]
    width, height = pose.header.dimensions.width, pose.header.dimensions.height
    repaired = reconstruct(data, conf, width, height, "world")

Input is the .pose format (read and written by `bisindo_reproduction.pose_io`). The video and pose data are not included in this repository (see `data/` in the root `.gitignore`).

## Videos

scripts/render_depth_video.py makes a 2 by 2 matplotlib video: front view, then side views with the baseline z, the raw MediaPipe z, and the repaired z. It needs ffmpeg.

    uv run --with matplotlib python scripts/render_depth_video.py clip.pose out/clip

scripts/render_3d_video.py makes a rotating 3D view of raw versus repaired.

## Avatar

The avatar scripts drive a mannequin in Blender from the skeleton, raw depth on the left and repaired depth on the right. Bone lengths are fixed, so raw depth shows up as wrong bone directions instead of stretching. The difference is clear on the flagged clips and small on most others. The face is rigid and there is no user study, so this is an illustration and not evidence.

    uv run --with matplotlib python scripts/export_avatar_all.py POSE_DIR runs/avatar/npz --workers 4
    blender -b -P scripts/blender_character.py -- runs/avatar/npz runs/avatar/videos

blender_character.py was run with Blender 4.2 LTS. avatar_rig.py defines the bones and has no Blender dependency.

## Layout

    src/bisindo_depth/  depth repair and evaluation; recognition data, features, model, training
    scripts/            stage*.sh experiment runs, video rendering, the Blender avatar
    tests/              unit tests
    results/            checked-in summaries (runs/ is local and ignored)
