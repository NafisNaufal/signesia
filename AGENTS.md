# BISINDO Skripsi Reproduction

## Goal and source

Reproduce the methodology and implementation in `docs/Skripsi.pdf` as faithfully as possible. Treat the thesis as the primary specification. This is a scientific reproduction project, not a code optimization or a new research method.

Follow implementation details stated in the thesis. Do not silently change algorithms, constants, landmark indices or ordering, confidence handling, formulas, thresholds, normalization, or evaluation procedures.

When the thesis is ambiguous or its sections conflict:

1. State what is unclear and cite the relevant section or page.
2. Separate explicit statements from inferences and assumptions.
3. Choose the smallest reasonable assumption and record it in `REPRODUCTION_NOTES.md`.
4. Record differences between the thesis results and reproduced results in `REPRODUCTION_DIFFERENCES.md`. Never tune an algorithm just to match a reported number.

## Reproduction pipeline

Follow the stages in `REPRODUCTION_PLAN.md`:

1. Video extraction with MediaPipe Holistic 0.10.21
2. Raw pose representation with 576 landmarks per frame
3. Reduction to 178 landmarks
4. Temporal cubic-spline interpolation with the thesis fallback behavior
5. Shoulder-width normalization
6. Evaluation using Completeness Rate, temporal consistency, velocity, and acceleration or jitter

The target counts are 33 pose, 33 pose world, 468 face, 21 left hand, and 21 right hand landmarks in the raw representation. The reduced representation contains 8 body, 128 face, 21 left hand, and 21 right hand landmarks. Use the exact mapping documented from the thesis. Do not guess indices when the source is unclear.

## Scope and workflow

- Work on one pipeline stage at a time, following `REPRODUCTION_PLAN.md`.
- Validate a stage before starting the next. Cite the thesis section or page in relevant code comments or documentation.
- Keep stages independently testable. Add tests for landmark mappings, formulas, and transformations.
- Validate extraction and processing on one video before running the full dataset.
- Dataset runners should use deterministic ordering, preserve filename mapping, resume safely, skip valid outputs, and log failures without silently repairing them.
- Do not add RTMPose, transformers, or other proposed research methods until the user asks for that work.
- Do not change unrelated code.
- Keep videos and generated pose datasets out of Git. Respect the existing `.gitignore` rules.

## Python environment

- Use `uv` to manage the project environment and dependencies.
- Keep `pyproject.toml` and `uv.lock` in sync. Run project commands through `uv run`.
- The reproduction target uses `mediapipe==0.10.21`. Pin important dependencies after compatibility is confirmed.
- Use a Python version compatible with the pinned dependencies and document the choice in `REPRODUCTION_NOTES.md`.

## Results

Save per-file evaluation in `results/per_file.csv` and aggregate metrics in `results/summary.json`. Report extraction and processing counts, frame totals, failures, and shape distributions. Compare reproduced numbers with the thesis in `REPRODUCTION_DIFFERENCES.md`, including plausible sources of discrepancy. Do not hard-code reported values or alter algorithms to force a match.

## Research beyond the reproduction

`research/bisindo-depth/` is a separate `uv` project (package `bisindo_depth`) for the user-requested follow-up work: depth (z) restoration for MediaPipe poses and low-resource BISINDO sign recognition. It reuses `bisindo_reproduction` but must not change it. No conference or publication is targeted yet. Its README explains the code; `docs/research/bisindo-depth/study_notes.md` records the design and results.
