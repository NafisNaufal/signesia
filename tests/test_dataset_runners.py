import json
from pathlib import Path

import numpy as np

from bisindo_reproduction.extraction import dataset as extraction_dataset
from bisindo_reproduction.pose_io import Pose
from bisindo_reproduction.processing import cli as processing_cli


def test_processing_runner_resumes_valid_output_and_logs_failures(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    raw_path = input_dir / "b.pose"
    raw_path.write_bytes(b"raw")
    log_path = tmp_path / "processing.jsonl"

    calls = []

    class FakePose:
        pass

    def fake_process_one(input_path, output_path, *, interpolate, force):
        calls.append((Path(input_path).name, interpolate, force))
        return {"input": str(input_path), "output": str(output_path), "status": "success", "frames": 2}

    monkeypatch.setattr(processing_cli, "process_one", fake_process_one)
    summary = processing_cli.process_dataset(input_dir, output_dir, log_path=log_path, progress=False)
    assert summary["succeeded"] == 1
    assert calls == [("b.pose", False, False)]
    record = json.loads(log_path.read_text().strip())
    assert record["status"] == "success"


def test_extraction_runner_uses_sorted_video_order_and_isolates_failures(monkeypatch, tmp_path):
    input_dir = tmp_path / "videos"
    output_dir = tmp_path / "poses"
    input_dir.mkdir()
    for name in ("b.mp4", "a.mp4"):
        (input_dir / name).write_bytes(b"video")
    log_path = tmp_path / "extraction.jsonl"
    calls = []

    def fake_extract(input_path, output_path, **kwargs):
        calls.append(Path(input_path).name)
        if Path(input_path).stem == "b":
            raise RuntimeError("bad video")
        return {"input": str(input_path), "output": str(output_path), "frames": 1, "fps": 30.0, "landmarks": 576, "missing_components": {}}

    monkeypatch.setattr(extraction_dataset, "extract_video_to_file", fake_extract)
    summary = extraction_dataset.extract_dataset(input_dir, output_dir, log_path=log_path, progress=False)
    assert calls == ["a.mp4", "b.mp4"]
    assert summary["succeeded"] == 1
    assert summary["failed"] == 1
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [record["status"] for record in records] == ["success", "failed"]
