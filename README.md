# BISINDO Skripsi Reproduction

This repository reproduces the implementation described in
the undergraduate thesis by Naufal Afkaar (Universitas Brawijaya, 2026), in staged
form. The thesis PDF is used locally as `docs/Skripsi.pdf` and is not included
in this repository:

```text
1,033 MP4 videos
  -> MediaPipe Holistic 0.10.21
  -> raw .pose (576 landmarks)
  -> reduction (178 landmarks)
  -> cubic interpolation
  -> shoulder normalization
  -> CR / temporal / velocity / acceleration evaluation
```

The thesis is the scientific specification. The project does not replace its
algorithms with newer alternatives or tune parameters to match reported
numbers. Known thesis/code contradictions are recorded in
[`REPRODUCTION_PLAN.md`](REPRODUCTION_PLAN.md) and
`REPRODUCTION_NOTES.md`.

## Environment

The target is Python 3.10 with `mediapipe==0.10.21`. This machine is Apple
Silicon and has no conda installation, so the project uses a uv-managed
CPython 3.10 environment in `.venv`. The environment files intentionally pin
the thesis MediaPipe version and compatible major dependency ranges.

## Staged workflow

The implementation is kept independently testable by stage. The thesis source
and page references for each stage are in `REPRODUCTION_PLAN.md`; do not run a
later stage until the preceding one has passed its one-video checks.

Generated pose data under `data/` is local and ignored by Git. Source videos
are not part of the repository history.

## uv commands

    uv sync --extra test
    uv run pytest -q

Raw extraction for one video:

    uv run video_to_pose -i data/videos/a.mp4 -o data/pose_original/a.pose

Full dataset extraction and processing:

    uv run extract_dataset data/videos data/pose_original --force --summary results/raw_extraction_summary.json
    uv run process_poses data/pose_original data/pose_processed --interpolate --force --summary results/processing_summary.json
    uv run evaluate_dataset --original data/pose_original --processed data/pose_processed --output-dir results
    uv run python scripts/write_reproduction_differences.py

The dataset runners sort filenames, skip valid existing outputs on reruns,
isolate per-file failures, and write JSONL logs under `results/`. Use `--force`
only when intentionally regenerating an existing stage.
