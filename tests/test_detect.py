"""The optional inference CLI must remain testable without villa or PyTorch."""

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from zalign import detect
from zalign.cli import main
from zalign.io import write_input_zarr
from zalign.resample import pool_21


@pytest.mark.parametrize("view", [0, 1, 2])
def test_transform_roi(view):
    a = np.arange(2 * 11 * 19).reshape(2, 11, 19)
    bounds = (2, 6, 3, 13)
    t = detect.transform(a, view)
    np.testing.assert_array_equal(detect.transform(t, view, True), a)
    y0, y1, x0, x1 = detect.view_bounds(bounds, a.shape[-2:], view)
    crop = t[:, y0:y1, x0:x1]
    np.testing.assert_array_equal(detect.transform(crop, view, True), a[:, 2:6, 3:13])


def test_source_region_context_and_guardrails():
    a = np.zeros((24, 600, 680), np.uint8)
    v, roi = detect.read_crop(a, [33, 300, 200, 665], True)
    assert v.shape == (24, 428, 608)
    assert roi == (33, 300, 128, 593)
    with pytest.raises(ValueError):
        detect.read_crop(a, None, False)
    with pytest.raises(ValueError):
        detect.read_crop(a, [-1, 300, 200, 300], True)
    with pytest.raises(ValueError):
        detect.read_crop(a, [0, 0, 10, 16], True)


def test_native_layer_sampling():
    ramp = np.broadcast_to(np.arange(24, dtype=np.uint8)[:, None, None], (24, 5, 517))
    assert np.array_equal(detect.model_input(ramp, None, 0, True), ramp[2:23])
    assert np.array_equal(detect.model_input(ramp, None, -1, True), ramp[1:22])
    shift = np.full(ramp.shape[1:], 0.75, np.float32)
    np.testing.assert_array_equal(
        detect.model_input(ramp, shift, 1, True)[:, 0, 516],
        np.clip(np.arange(4, 25), 0, 23),
    )


def test_fine_sampling():
    a = np.random.default_rng(126).integers(0, 256, (109, 17, 27), dtype=np.uint8)
    np.testing.assert_array_equal(detect.model_input(a, None, 0, False), pool_21(a))
    shift = np.full(a.shape[1:], 0.5, np.float32)
    np.testing.assert_array_equal(
        detect.model_input(a, shift, 1, False), pool_21(a, shift + 4)
    )


def test_agreement_fallback_and_limit():
    a = np.tile(np.arange(80, dtype=np.float32), (72, 1))
    b = np.flip(a, 1).copy()
    for x, y in [(a, b), (np.ones_like(a), a)]:
        np.testing.assert_array_equal(detect.blend(a, x, y), gaussian_filter(a, 5))
    np.testing.assert_allclose(detect.blend(a, b, b), gaussian_filter((a + b) / 2, 5))
    with pytest.raises(ValueError):
        detect.blend(a, b, b[:-1])


def test_direction():
    x = np.arange(150, dtype=np.uint8).reshape(10, 15)
    assert detect.choose_direction({"forward": [x, x], "reverse": [x, x]}) == "forward"
    assert (
        detect.choose_direction({"forward": [x // 2, x], "reverse": [x, x]})
        == "reverse"
    )


def fake_runner(calls):
    def predict(data, roi, direction):
        calls.append(direction)
        y0, y1, x0, x1 = roi or (0, data.shape[1], 0, data.shape[2])
        return (data[10, y0:y1, x0:x1],) * 2

    return predict


@pytest.mark.parametrize(
    "preset,direction,passes",
    [
        ("adaptive", "forward", 28),
        ("adaptive", "auto", 30),
        ("adaptive", "both", 56),
        ("compact", "reverse", 12),
        ("compact", "auto", 16),
        ("unaligned", "forward", 12),
        ("transformed", "forward", 16),
        ("smoothed", "auto", 14),
        ("d6", "forward", 12),
    ],
)
def test_exact_map_and_cost(preset, direction, passes):
    texture = np.random.default_rng(0).integers(1, 255, (48, 86), dtype=np.uint8)
    a = np.broadcast_to(texture, (24, 48, 86))
    calls = []
    test, used = detect.predict_volume(
        a,
        (1, 38, 4, 69),
        fake_runner(calls),
        native=True,
        preset=preset,
        direction=direction,
    )
    assert used == ("forward" if direction == "auto" else direction)
    assert len(calls) * 2 == passes
    expected = gaussian_filter(texture[1:38, 4:69].astype(np.float32), 5) / 255
    if preset == "d6":
        expected = texture[1:38, 4:69].astype(np.float32) / 255
    np.testing.assert_allclose(test, expected, atol=1e-6)


def test_detect_cli(tmp_path, monkeypatch):
    src = tmp_path / "input.zarr"
    write_input_zarr(src, np.full((24, 45, 61), 88, np.uint8), {})
    out = tmp_path / "prediction.tif"
    checkpoints = [tmp_path / "a.pth", tmp_path / "b.pth"]
    for p in checkpoints:
        p.touch()
    monkeypatch.setattr(detect, "villa_runner", lambda ck, device: fake_runner([]))
    args = [
        "detect",
        str(src),
        *map(str, checkpoints),
        str(out),
        "--native",
        "--roi",
        "0",
        "28",
        "9",
        "48",
    ]
    assert main(args) == 0
    pred = tifffile.imread(out)
    assert pred.shape == (28, 39) and pred.dtype == np.float32
    np.testing.assert_allclose(pred, 88 / 255)
    with pytest.raises(SystemExit, match="exists"):
        main(args)
