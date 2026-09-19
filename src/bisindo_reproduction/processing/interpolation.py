"""Stage 3: reproduce ``NumPyPoseBody.interpolate`` from the thesis.

Source: ``docs/Skripsi.pdf`` pp. 91-96, Tabel 5.34-5.35.  The implementation
uses SciPy ``interp1d`` with the same adaptive fallback and leaves samples
outside the first/last observed time point as zeros rather than extrapolating.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.ma as ma
from scipy.interpolate import interp1d

from ..pose_io import Pose, PoseBody


def interpolate_body(
    body: PoseBody,
    *,
    new_fps: float | None = None,
    kind: str = "cubic",
) -> PoseBody:
    """Interpolate one body using the thesis's exact array traversal."""

    if new_fps is None:
        new_fps = body.fps

    frames_count = body.data.shape[0]
    if frames_count == 1:
        raise ValueError("Can't interpolate single frame")

    new_frames_count = round(frames_count * new_fps / body.fps)
    steps = np.linspace(0, 1, frames_count)
    new_steps = np.linspace(0, 1, new_frames_count)

    transposed = body.points_perspective()
    masked_confidence = ma.array(body.confidence, mask=body.confidence == 0)
    confidence = ma.expand_dims(masked_confidence.transpose(), axis=3)
    points = ma.concatenate([transposed, confidence], axis=3)

    new_people: list[np.ndarray] = []
    for people in points:
        new_landmarks: list[np.ndarray] = []
        for landmark_frames in people:
            mask = landmark_frames.transpose()[-1].mask
            partial_steps = ma.array(steps, mask=mask).compressed()

            if partial_steps.shape[0] == 0:
                new_landmarks.append(np.zeros((new_frames_count, landmark_frames.shape[1])))
                continue

            partial_frames = landmark_frames.compressed().reshape(
                partial_steps.shape[0], landmark_frames.shape[1]
            )
            if len(partial_steps) == 1:
                # Preserve the thesis listing exactly.  With an unchanged
                # frame rate, the no-extrapolation slice contains the source
                # sample only, and all other target times remain zero.
                interpolator = lambda target_steps: partial_frames
            else:
                this_kind = (
                    kind
                    if len(partial_steps) > 3
                    else "quadratic"
                    if len(partial_steps) > 2 and kind == "cubic"
                    else "linear"
                )
                interpolator = interp1d(
                    partial_steps,
                    partial_frames,
                    axis=0,
                    kind=this_kind,
                )

            first_step = partial_steps[0]
            last_step = partial_steps[-1]
            if first_step == 0 and last_step == 1:
                new_landmarks.append(interpolator(new_steps))
                continue

            first_step_where = np.argwhere(new_steps >= first_step)
            first_step_index = first_step_where[0][0] if len(first_step_where) > 0 else 0
            last_step_where = np.argwhere(new_steps > last_step)
            last_step_index = last_step_where[0][0] if len(last_step_where) > 0 else len(new_steps)

            if first_step_index == last_step_index:
                new_landmarks.append(
                    np.zeros((len(new_steps), landmark_frames.shape[1]))
                )
            else:
                frame_data = interpolator(new_steps[first_step_index:last_step_index])
                new_landmarks.append(
                    np.concatenate(
                        [
                            np.zeros((first_step_index, landmark_frames.shape[1])),
                            np.array(frame_data),
                            np.zeros(
                                (
                                    len(new_steps) - last_step_index,
                                    landmark_frames.shape[1],
                                )
                            ),
                        ]
                    )
                )

        new_people.append(np.stack(new_landmarks, axis=0))

    new_data = np.stack(new_people, axis=0).transpose([2, 1, 0, 3])
    dimensions, confidence = np.split(new_data, [-1], axis=3)
    confidence = np.squeeze(confidence, axis=3)
    return PoseBody(fps=new_fps, data=dimensions, confidence=confidence)


def interpolate_pose(
    pose: Pose,
    *,
    new_fps: float | None = None,
    kind: str = "cubic",
) -> Pose:
    """Return a copy of a pose with only its body temporally interpolated."""

    body = interpolate_body(pose.body, new_fps=new_fps, kind=kind)
    return Pose(header=pose.header, body=body)


def interpolate_pose_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    new_fps: float | None = None,
    kind: str = "cubic",
) -> dict[str, object]:
    source = Pose.from_file(str(input_path))
    interpolated = interpolate_pose(source, new_fps=new_fps, kind=kind)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    interpolated.write_file(str(destination))
    return {
        "input": str(input_path),
        "output": str(output_path),
        "input_frames": int(source.body.data.shape[0]),
        "output_frames": int(interpolated.body.data.shape[0]),
        "input_fps": source.body.fps,
        "output_fps": interpolated.body.fps,
        "landmarks": interpolated.header.total_points,
        "kind": kind,
    }
