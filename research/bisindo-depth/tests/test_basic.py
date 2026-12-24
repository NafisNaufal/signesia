import numpy as np
import torch

from bisindo_depth.data import augment, resample
from bisindo_depth.features import POINT_SETS
from bisindo_depth.indexes import WL_BISINDO_GLOSSES, _WL_NAME
from bisindo_depth.model import SignModel, span_mask


def test_point_sets_follow_reduced_layout():
    body_hands = POINT_SETS["body_hands"]
    assert body_hands[:8] == list(range(8))  # thesis body points
    assert body_hands[8:] == list(range(136, 178))  # left + right hands
    assert len(POINT_SETS["full178"]) == 178


def test_wl_bisindo_labels_and_names():
    assert len(WL_BISINDO_GLOSSES) == 32
    assert WL_BISINDO_GLOSSES[0] == "air" and WL_BISINDO_GLOSSES[9] == "saya" and WL_BISINDO_GLOSSES[31] == "malam"
    assert _WL_NAME.match("signer4_label31_sample10").groups() == ("4", "31", "10")


def test_resample_keeps_order_and_length():
    xy = np.arange(10, dtype=np.float32).reshape(10, 1, 1).repeat(2, -1)
    conf = np.ones((10, 1), np.float32)
    out, c = resample(xy, conf, 4)
    assert out.shape == (4, 1, 2) and c.shape == (4, 1)
    assert np.all(np.diff(out[:, 0, 0]) >= 0)
    long, _ = resample(xy[:3], conf[:3], 8)  # upsampling repeats frames
    assert long.shape[0] == 8 and set(long[:, 0, 0]) <= {0.0, 1.0, 2.0}


def test_augment_keeps_missing_points_zero():
    rng = np.random.default_rng(0)
    xy = np.ones((5, 3, 2), np.float32)
    conf = np.ones((5, 3), np.float32)
    conf[:, 1] = 0
    out = augment(xy, conf, rng)
    assert np.all(out[:, 1] == 0) and not np.allclose(out[:, 0], 1)


def test_masked_gaussian_ignores_undetected_frames():
    from bisindo_depth.data import masked_gaussian

    v = np.array([[1.0], [1.0], [0.0], [1.0], [1.0]])
    m = np.array([[True], [True], [False], [True], [True]])
    out = masked_gaussian(v, m, sigma=1.0)
    assert out[2, 0] == 0.0  # missing frame stays missing
    assert np.allclose(out[[0, 1, 3, 4], 0], 1.0)  # the zero gap does not pull values down


def test_input_spec_channels_and_augment_3d():
    from bisindo_depth.data import InputSpec

    assert InputSpec("xyz").indices == [0, 1, 2] and InputSpec("z").indices == [2]
    assert InputSpec("xy", smooth_z=2).needs_z and not InputSpec("xy").needs_z
    rng = np.random.default_rng(1)
    coords = np.ones((4, 2, 3), np.float32)
    out = augment(coords, np.ones((4, 2), np.float32), rng)
    assert out.shape == (4, 2, 3) and np.allclose(out[..., 2], out[0, 0, 2])  # z only scaled


def test_depth_modes_scale_and_anchor():
    from bisindo_reproduction.extraction.holistic import raw_holistic_header
    from bisindo_reproduction.pose_io import Pose, PoseBody

    from bisindo_depth.features import apply_depth_mode

    def make():
        data = np.zeros((2, 1, 576, 3), np.float32)
        conf = np.ones((2, 1, 576), np.float32)
        data[:, :, 15, 2] = 0.1  # left wrist depth (raw units)
        data[:, :, 501:522, 2] = 0.01  # left hand depth relative to its wrist
        return Pose(raw_holistic_header(1000, 500), PoseBody(30, data, conf))

    assert np.allclose(apply_depth_mode(make(), "thesis").body.data.data[0, 0, 15, 2], 0.1)
    scaled = apply_depth_mode(make(), "scaled").body.data.data
    assert np.isclose(scaled[0, 0, 15, 2], 100.0) and np.isclose(scaled[0, 0, 501, 2], 10.0)
    anchored = apply_depth_mode(make(), "anchored").body.data.data
    assert np.isclose(anchored[0, 0, 501, 2], 110.0)  # wrist depth + relative hand depth


def test_span_mask_ratio_and_model_shapes():
    mask = span_mask(2, 64, 0.4, torch.Generator().manual_seed(0))
    assert mask.shape == (2, 64) and 0.15 < mask.float().mean() <= 0.45
    model = SignModel(50, num_classes=32)
    xy, conf = torch.zeros(2, 64, 50, 2), torch.ones(2, 64, 50)
    assert model.classify(xy, conf).shape == (2, 32)
    assert model.reconstruct(xy, conf, mask).shape == (2, 64, 50, 2)
    model3 = SignModel(50, num_classes=32, in_ch=3)
    xyz = torch.zeros(2, 64, 50, 3)
    assert model3.classify(xyz, conf).shape == (2, 32)
    assert model3.reconstruct(xyz, conf, mask).shape == (2, 64, 50, 3)


def test_depth_repair_calibrated_world_and_anchoring():
    from bisindo_depth.depth_repair import reconstruct

    T = 3
    data = np.zeros((T, 576, 3))
    conf = np.ones((T, 576))
    W, H = 1000.0, 500.0
    data[:, 11, :2], data[:, 12, :2] = [600, 200], [400, 200]  # image shoulders 200 px apart
    data[:, 543 + 11] = [0.2 * W, 0.0, 0.0]  # world shoulders 0.4 m apart (x stored *W by thesis)
    data[:, 543 + 12] = [-0.2 * W, 0.0, 0.0]
    data[:, 15, 2] = 0.1  # left wrist image z (raw units)
    data[:, 543 + 15, 2] = -0.3  # left wrist world z (m)
    data[:, 501:522, 2] = 0.01  # left hand z relative to wrist
    data[:, 0, 2], data[:, 543, 2] = 0.05, -0.2  # nose image / world z
    data[:, 33:501, 2] = 0.002  # face z relative to face
    cal = reconstruct(data, conf, W, H, "calibrated", alpha_body=0.3, alpha_hand=1.5)
    assert np.isclose(cal[0, 15, 2], 0.1 * W * 0.3)  # 30 px
    assert np.isclose(cal[0, 501, 2], 0.01 * W * 1.5 + 30.0)  # anchored to calibrated wrist
    assert np.isclose(cal[0, 33, 2], 0.002 * W + 0.05 * W * 0.3)  # face anchored to nose
    world = reconstruct(data, conf, W, H, "world", alpha_hand=1.5)
    ppm = 200 / 0.4  # 500 px per metre
    assert np.isclose(world[0, 15, 2], -0.3 * ppm)
    assert np.isclose(world[0, 501, 2], 0.01 * W * 1.5 - 0.3 * ppm)


def _raw_clip():
    data = np.zeros((3, 576, 3))
    conf = np.ones((3, 576))
    data[:, 11, :2], data[:, 12, :2] = [600, 200], [400, 200]
    data[:, 543 + 11] = [0.2 * 1000.0, 0.0, 0.0]
    data[:, 543 + 12] = [-0.2 * 1000.0, 0.0, 0.0]
    data[:, 15, 2] = 0.1
    data[:, 543 + 15, 2] = -0.3
    data[:, 501:522, 2] = 0.01
    return data, conf, 1000.0, 500.0


def test_depth_repair_scaled_multiplies_z_by_width():
    from bisindo_depth.depth_repair import reconstruct

    data, conf, w, h = _raw_clip()
    assert np.isclose(reconstruct(data, conf, w, h, "scaled")[0, 15, 2], 0.1 * w)


def test_depth_repair_undetected_hand_gets_zero_depth():
    from bisindo_depth.depth_repair import reconstruct

    data, conf, w, h = _raw_clip()
    conf[:, 501:522] = 0
    assert np.all(reconstruct(data, conf, w, h, "world")[:, 501:522, 2] == 0)


def test_depth_repair_rejects_unknown_mode():
    import pytest

    from bisindo_depth.depth_repair import reconstruct

    data, conf, w, h = _raw_clip()
    with pytest.raises(ValueError):
        reconstruct(data, conf, w, h, "nope")
