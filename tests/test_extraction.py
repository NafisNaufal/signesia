"""Stage 1 extraction tests using a deterministic fake Holistic graph."""

from types import SimpleNamespace

import numpy as np

from bisindo_reproduction.extraction import holistic


class _FakeCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        values = {
            holistic.cv2.CAP_PROP_FRAME_WIDTH: 8,
            holistic.cv2.CAP_PROP_FRAME_HEIGHT: 6,
            holistic.cv2.CAP_PROP_FPS: 30.0,
        }
        return values[property_id]

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


def _landmarks(count, visibility=1.0):
    return [SimpleNamespace(x=0.1, y=0.2, z=0.3, visibility=visibility) for _ in range(count)]


class _FakeHolistic:
    last_instance = None

    def __init__(self, **config):
        self.config = config
        self.calls = 0
        self.closed = False
        _FakeHolistic.last_instance = self

    def process(self, frame):
        self.calls += 1
        face = None if self.calls == 1 else SimpleNamespace(landmark=_landmarks(468))
        return SimpleNamespace(
            pose_landmarks=SimpleNamespace(landmark=_landmarks(33, visibility=0.8)),
            face_landmarks=face,
            left_hand_landmarks=SimpleNamespace(landmark=_landmarks(21)),
            right_hand_landmarks=SimpleNamespace(landmark=_landmarks(21)),
            pose_world_landmarks=SimpleNamespace(landmark=_landmarks(33, visibility=0.7)),
        )

    def close(self):
        self.closed = True


def test_extract_video_shape_frame_count_and_missing_behavior(monkeypatch, tmp_path):
    input_path = tmp_path / "fake.mp4"
    input_path.write_bytes(b"placeholder")
    captures = []

    def make_capture(_path):
        capture = _FakeCapture([np.zeros((6, 8, 3), dtype=np.uint8) for _ in range(2)])
        captures.append(capture)
        return capture

    monkeypatch.setattr(holistic.cv2, "VideoCapture", make_capture)
    monkeypatch.setattr(holistic.mp_holistic, "Holistic", _FakeHolistic)

    pose, metadata, missing = holistic.extract_video(input_path, progress=False)

    assert metadata.frames == 2
    assert metadata.width == 8
    assert metadata.height == 6
    assert metadata.fps == 30.0
    assert pose.header.total_points == 576
    assert pose.body.data.shape == (2, 1, 576, 3)
    assert pose.body.confidence.shape == (2, 1, 576)
    assert missing["FACE_LANDMARKS"] == 1
    assert missing["LEFT_HAND_LANDMARKS"] == 0
    assert np.all(pose.body.confidence[0, 0, 33:501] == 0)
    assert np.all(pose.body.confidence[1, 0, 33:501] == 1)
    assert _FakeHolistic.last_instance.closed
    assert captures[0].released
