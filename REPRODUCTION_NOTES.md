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
- Dependency compatibility will be recorded after the isolated import check.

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
