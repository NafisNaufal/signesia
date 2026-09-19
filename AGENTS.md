The skripsi pipeline we need to reproduce is:
1,033 BISINDO videos → MediaPipe Holistic 0.10.21 → 576 landmarks → reduce to 178 → cubic-spline interpolation → shoulder-width normalization → evaluation using CR, temporal consistency, velocity, acceleration. 
And the thesis actually has implementation sections for extraction, processing, interpolation, normalization, and evaluation, so Codex should treat those chapters as the specification rather than inventing its own pipeline. 
1. Make a clean reproduction repo
Something like:
bisindo-skripsi-reproduction/
├── AGENTS.md
├── README.md
├── pyproject.toml
│
├── docs/
│   └── Skripsi.pdf
│
├── data/
│   ├── videos/
│   ├── pose_original/
│   └── pose_processed/
│
├── src/
│   ├── extraction/
│   ├── processing/
│   ├── evaluation/
│   └── visualization/
│
├── scripts/
├── tests/
└── results/
I would not commit the 1k videos to Git. Put them under data/videos/ and add the data folders to .gitignore.
Then open that directory in Codex Desktop or run Codex from that repo.
Current Codex supports project-specific instructions through AGENTS.md; Codex reads those instructions automatically for tasks in the repository. OpenAI Developers
2. Give Codex an AGENTS.md first
This part is important. Otherwise, halfway through the reproduction Codex might start “improving” the thesis implementation.
I would put this in it:
# Project: BISINDO Skripsi Reproduction

## Goal

Reproduce the methodology and implementation described in docs/Skripsi.pdf
as faithfully as possible.

This is a scientific reproduction project, NOT a refactoring or optimization
project.

## Primary source

docs/Skripsi.pdf is the authoritative specification.

When implementation details are given explicitly in the thesis:
- follow them exactly;
- do not replace algorithms with newer or "better" alternatives;
- do not silently change constants, landmark indices, formulas, thresholds,
  preprocessing, or evaluation procedures.

If something is ambiguous or missing:
1. identify the ambiguity;
2. document the assumption;
3. choose the smallest reasonable implementation;
4. do not pretend the assumption came from the thesis.

## Reproduction target

The expected high-level pipeline is:

video
-> MediaPipe Holistic
-> raw .pose skeleton
-> 576 landmarks
-> reduction to 178 landmarks
-> cubic spline interpolation
-> shoulder-width-based normalization
-> processed .pose skeleton
-> quantitative evaluation

The main evaluation metrics are:
- Completeness Rate
- Temporal Consistency Loss
- Mean Velocity
- Mean Acceleration / jitter

## Important rules

- Do not implement the proposed new research yet.
- Do not add RTMPose yet.
- Do not add Transformers or deep learning reconstruction yet.
- Do not replace cubic spline.
- Do not optimize for speed until reproduction is validated.
- Do not modify code unrelated to the current task.
- Keep each reproduction stage independently testable.
- Add tests for formulas and landmark transformations.
- Record all deviations from the thesis in REPRODUCTION_NOTES.md.

## Python

Prefer a reproducible isolated environment.

MediaPipe version for the reproduction target:
mediapipe==0.10.21

Pin important dependencies once compatibility is confirmed.

## Validation

For every implementation stage:
1. cite the relevant thesis section/page in comments or documentation;
2. produce a small test on one video;
3. inspect output shape and numerical properties;
4. only then proceed to the next stage.
You can create it manually, or Codex CLI currently has /init for creating an AGENTS.md, then edit it to contain these rules. OpenAI Developers
3. DO NOT start by saying "reproduce this thesis"
This would be my first Codex prompt:
Read docs/Skripsi.pdf carefully.

Do not write implementation code yet.

I want to scientifically reproduce the implementation described in the thesis.

First, create REPRODUCTION_PLAN.md.

Extract from the thesis:

1. exact input video requirements;
2. software/library versions;
3. raw MediaPipe configuration;
4. exact definition of the 576 landmarks;
5. .pose file structure;
6. exact 178-landmark reduction:
   - retained body landmarks;
   - retained face landmarks;
   - both hands;
7. missing-landmark representation and confidence handling;
8. cubic-spline interpolation procedure and fallback behavior;
9. coordinate normalization procedure and formulas;
10. Completeness Rate formula;
11. Temporal Consistency Loss formula;
12. velocity calculation;
13. acceleration/jitter calculation;
14. CLI commands/interfaces described in Chapter 5;
15. expected outputs and reported numerical results.

For every item, include the thesis page/section where you found it.

Separate findings into:
- explicitly specified;
- inferred from code snippets;
- ambiguous/not specified.

Do not fill missing details from general knowledge.

After writing REPRODUCTION_PLAN.md, stop.
Let Codex stop there.
This gives you a specification before code touches anything.
4. Review the plan before implementation
You want Codex to identify things such as:
RAW:

33 pose
33 pose world
468 face
21 left hand
21 right hand

Total = 576
That is consistent with the methodology in the thesis, where the raw skeleton contains those four groups. The processed representation then becomes 178 landmarks. 
Don't allow Codex to casually decide:
"MediaPipe Holistic normally outputs 543, so I'll use 543."

No.
That's exactly the sort of "correction" we don't want during reproduction.
The skripsi counts both:
POSE_LANDMARKS       33
POSE_WORLD_LANDMARKS 33
FACE                 468
LEFT_HAND             21
RIGHT_HAND            21
-------------------------
TOTAL                 576
5. Environment reproduction
Once REPRODUCTION_PLAN.md looks correct, prompt:
Now implement only the reproducible Python environment.

Read REPRODUCTION_PLAN.md and the corresponding sections of the thesis.

Create:
- pyproject.toml or requirements.txt
- .python-version if appropriate
- basic src package structure
- tests directory
- .gitignore

The thesis uses MediaPipe 0.10.21.

Do not implement extraction yet.

Choose a Python version that is actually compatible with MediaPipe 0.10.21
on this machine and document the choice in REPRODUCTION_NOTES.md.

Verify that imports work.

Stop after the environment is successfully reproducible.
You are on Apple Silicon, so this stage matters.
I would strongly prefer a dedicated conda environment rather than your system Python.
Something approximately like:
conda create -n bisindo-repro python=3.11
conda activate bisindo-repro
but let Codex verify compatibility before pinning it.
6. Implement ONE VIDEO first
Next prompt:
Implement Stage 1 only: raw skeleton extraction.

Use the implementation described in the thesis.

Requirements:

video
-> cv2.VideoCapture
-> frame-by-frame reading
-> BGR to RGB
-> MediaPipe Holistic 0.10.21
-> collect all components required by the thesis
-> produce exactly 576 landmarks per frame
-> preserve confidence/missing detection behavior
-> save to the .pose representation described in the thesis

Do not implement:
- landmark reduction
- interpolation
- normalization
- evaluation

Add tests that verify:
- landmark count is 576;
- frame count matches processed video frames;
- dimensions and confidence arrays are valid.

Add a CLI matching the thesis interface as closely as possible.

Test it on ONE video only.

Report:
- input frames;
- output frames;
- landmark count;
- FPS metadata;
- missing component counts.

Then stop.
The thesis describes essentially this extraction flow: cv2.VideoCapture, get video metadata, iterate frames, convert BGR→RGB, run Holistic, collect landmarks, write .pose. That staged design is intentional. 
7. Visually inspect it
Before doing any processing, get Codex to create a visualizer:
Implement a minimal visualization utility for raw .pose files.

Overlay the extracted skeleton on the corresponding source video or render it
side-by-side.

Do not change the extraction algorithm.

Use it only for debugging/reproduction verification.
Then inspect:
- wrists;
- fingers;
- face;
- shoulders;
- missing hands;
- frames before/after fast motion.
This catches mistakes that an array shape test won't.
8. Reproduce the 576 → 178 reduction
Only after raw extraction works:
Implement Stage 2 only: reproduce reduce_holistic from the thesis.

Read the thesis sections describing landmark reduction and the relevant
implementation snippets.

The output must contain exactly 178 landmarks:

- 8 body landmarks
- 128 face landmarks
- 21 left-hand landmarks
- 21 right-hand landmarks

Do not guess landmark indices.

Extract the exact body and facial landmark indices from the thesis.

Create a constant mapping with clear names and document the thesis source.

Add unit tests asserting:
- input = 576 landmarks;
- output = 178 landmarks;
- ordering matches the thesis;
- hand landmarks are preserved correctly.

Do not interpolate or normalize yet.

Stop after tests pass.
That expected 8 + 128 + 21 + 21 = 178 composition is explicitly part of the thesis pipeline. 
This stage needs particularly careful checking.
9. Reproduce cubic spline EXACTLY
Then:
Implement Stage 3 only: interpolation.

Follow the thesis implementation exactly.

Reproduce:
- handling of confidence == 0 / missing values;
- interpolation along the temporal dimension;
- cubic interpolation when sufficient observations exist;
- all fallback cases described by the thesis.

Do not replace it with another interpolation method.

Create synthetic unit tests where the expected interpolated coordinate can
be manually checked.

Test:
- no missing values;
- one internal missing frame;
- consecutive missing frames;
- missing at sequence boundaries;
- only 3 valid observations;
- only 2 valid observations;
- only 1 valid observation;
- 0 valid observations.

Do not normalize yet.
This is one of the most important parts because cubic spline is eventually our baseline.
We don't want "roughly equivalent interpolation." We want the same baseline.
10. Reproduce normalization
Next:
Implement Stage 4 only: spatial normalization.

Reproduce the exact shoulder-width normalization described in the thesis.

First write tests for the mathematical transformation using a tiny artificial
skeleton where the expected normalized coordinates can be calculated manually.

Do not modify the interpolation implementation.

Then apply the normalization to one real processed sequence.

Report:
- coordinates before normalization;
- shoulder width;
- normalization parameters;
- coordinates after normalization.

Stop afterward.
Do not let Codex use:
- bounding-box normalization;
- hip-centered normalization;
- min-max normalization;
unless that's exactly what the thesis says.
11. Reproduce all four metrics
Then:
Implement Stage 5: thesis evaluation.

Implement separately:

1. Completeness Rate
2. Temporal Consistency Loss
3. velocity statistics
4. acceleration/jitter statistics

Use exactly the equations and confidence filtering rules in the thesis.

Each metric must have unit tests using small arrays whose values can be
computed manually.

Do not tune formulas to match the reported results.

After unit tests pass, evaluate one original .pose and its processed version.

Create a JSON or CSV report containing all metrics.
The paper reports the target behavior you can eventually compare against: CR increasing from about 0.9568 → 0.9779, large reduction in temporal consistency loss, and mean acceleration falling from 4.3794 → 0.0152 over the full dataset. Skripsi.pdfPDF
Those are validation targets, not values Codex should hard-code.
12. Only then run all ~1k videos
Once one-video processing works:
The single-video reproduction has passed validation.

Now create a dataset-level runner.

Requirements:
- process every video independently;
- preserve filename mapping;
- resume after interruption;
- skip already valid outputs;
- log failures without stopping the whole dataset;
- deterministic ordering;
- save extraction and processing logs;
- do not change any scientific algorithm.

After extraction, report:
- number of videos;
- succeeded;
- failed;
- total frames;
- raw landmark shape distribution.

Do NOT perform automatic fixes for failed files.
Then process:
videos/
      ↓
pose_original/
      ↓
pose_processed/
Then:
Evaluate all paired original and processed files using the reproduced metrics.

Generate:
results/per_file.csv
results/summary.json

Do not modify any algorithm if the reproduced numbers differ from the thesis.

Instead create REPRODUCTION_DIFFERENCES.md listing:
- expected thesis value;
- reproduced value;
- absolute/relative difference;
- plausible sources of discrepancy.
That last instruction is very important.
Otherwise an agent might see:
expected 0.9779
actual 0.9741
and start tweaking parameters until the number matches.
That's no longer reproduction.
13. Use Git checkpoints
After every stage:
git add .
git commit -m "reproduce raw MediaPipe extraction"
Then:
git commit -m "reproduce 178 landmark reduction"
git commit -m "reproduce cubic spline interpolation"
git commit -m "reproduce shoulder normalization"
git commit -m "reproduce evaluation metrics"
That makes it extremely easy to identify where something changed.
Codex is designed to inspect/edit a local repo and execute its existing tools, so a Git-tracked project with clear task boundaries fits it very well. OpenAI Developers
14. Use Codex /review
After each major stage, use:
/review
or ask:
Review this implementation specifically for deviations from docs/Skripsi.pdf.

Do not suggest stylistic refactors.

Look for:
- wrong equations;
- wrong landmark indices;
- wrong landmark ordering;
- wrong confidence handling;
- wrong interpolation boundary behavior;
- wrong normalization;
- data leakage;
- silent fallbacks;
- version differences.

List scientific-reproduction issues first.
Current Codex CLI exposes /review specifically for reviewing changes. OpenAI Developers
The key strategy
So don't do:
Codex, reproduce Skripsi.pdf.
Do:
1. Read thesis → specification
2. Environment
3. One-video extraction
4. Verify 576
5. Verify visualization
6. Reduce 576→178
7. Verify
8. Cubic spline
9. Verify
10. Normalize
11. Verify
12. Metrics
13. Verify
14. Run all videos
15. Compare thesis results
Only when all of that is frozen do we create a new branch for your actual research:
git checkout -b research/failure-aware-restoration
and start adding:
RTMPose
↓
MediaPipe + RTMPose canonical mapping
↓
confidence/disagreement profiling
↓
failure-aware masking
↓
spatiotemporal Transformer
That clean separation will be extremely valuable later because you can say:
Commit/tag skripsi-reproduction = reproduced baseline.
Research branch = my proposed contribution.

I would even tag it:
git tag skripsi-reproduction-v1
before touching the new model.
If you're starting Codex right now, use the AGENTS.md above and make your first message only the REPRODUCTION_PLAN.md prompt. Don't ask it to code anything yet.