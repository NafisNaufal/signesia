# Reproduction Differences

This report compares measured dataset means with the numerical values
reported in docs/Skripsi.pdf. It is diagnostic only; no algorithm or
parameter is changed to reduce these differences.

- Paired files evaluated: 1033
- Theta: 0.5
- Original evaluation failures: 0
- Processed evaluation failures: 0

## Reported aggregate metrics

| Metric | Thesis original | Reproduced original | Abs. diff | Rel. diff | Thesis processed | Reproduced processed | Abs. diff | Rel. diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| completeness_rate | 0.9568 | 0.95673507 | 6.4926078e-05 | 6.7857523e-05 | 0.9779 | 0.97839672 | 0.0004967203 | 0.0005079459 |
| temporal_consistency_loss | 267.9 | 265.12566 | 2.774337 | 0.010355868 | 0.003028 | 0.0029551963 | 7.2803728e-05 | 0.024043503 |
| mean_velocity | 5.8659 | 5.8460154 | 0.019884551 | 0.0033898551 | 0.0198 | 0.019758276 | 4.1724269e-05 | 0.0021072863 |
| mean_acceleration | 4.3794 | 4.3563792 | 0.023020757 | 0.0052566008 | 0.0152 | 0.015203415 | 3.4147167e-06 | 0.00022465241 |
| p95_acceleration | 14.2037 | 14.160109 | 0.043591378 | 0.0030690157 | 0.0715 | 0.071184024 | 0.00031597556 | 0.0044192386 |

## Completeness by component

| Component | Thesis original | Reproduced original | Abs. diff | Rel. diff | Thesis processed | Reproduced processed | Abs. diff | Rel. diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pose_landmark | 0.6948 | 0.69302415 | 0.0017758452 | 0.0025559084 | 0.7537 | 0.75400854 | 0.00030854494 | 0.00040937368 |
| face_landmarks | 0.9978 | 0.99790121 | 0.00010120565 | 0.0001014288 | 0.9999 | 0.9998987 | 1.3021891e-06 | 1.3023193e-06 |
| left_hand_landmarks | 0.879 | 0.88066878 | 0.0016687815 | 0.0018984999 | 0.9346 | 0.93847435 | 0.0038743488 | 0.004145462 |
| right_hand_landmarks | 0.9438 | 0.94419046 | 0.00039046201 | 0.00041371266 | 0.9726 | 0.97274063 | 0.00014062897 | 0.00014459076 |
| pose_world_landmarks | 0.6948 | 0.69302415 | 0.0017758452 | 0.0025559084 | n/a | n/a | n/a | n/a |

## Thesis dataset-count references

| Quantity | Thesis reference | Reproduced |
|---|---:|---:|
| Input videos | 1,033 | 1033 |
| Paired files | 1,033 | 1033 |
| CR improved | 952 | 958 |
| CR decreased/unchanged | 81 | 75 |

## Plausible discrepancy sources

- The thesis may have used a different video edit, codec decode, or
  dataset snapshot even though the workspace contains 1,033 files.
- MediaPipe 0.10.21 behavior can vary through the installed
  platform/runtime delegate and OpenCV video decoding path.
- The thesis contains implementation ambiguities recorded in
  REPRODUCTION_NOTES.md, including the 128-vs-110 face wording and
  pose-world coordinate description.
- Reported thesis values are rounded aggregate references; this
  reproduction computes directly from per-file float data.

Any discrepancy should be investigated from input coverage, media
decoding, dependency behavior, or thesis implementation ambiguity;
it must not be corrected by tuning toward the reference values.
