"""Regression checks for the four-input workflow and published rank metrics."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from zalign import detect
from zalign.cli import D4_SET, main
from zalign.io import open_level, write_input_zarr


def test_four_matches_six(tmp_path):
    rng = np.random.default_rng(0)
    volume = rng.integers(1, 255, (94, 55, 79), dtype=np.uint8)
    src = write_input_zarr(tmp_path / "raw.zarr", volume, {})
    d4, d6 = tmp_path / "four", tmp_path / "six"
    for n, d in ((4, d4), (6, d6)):
        assert main([f"prepare-d{n}", str(src), str(d), "--level", "0"]) == 0
        assert len(list(d.glob("*.zarr"))) == n
    for name, _, _ in D4_SET:
        a, b = (open_level(str(d / (name + ".zarr")), "0")[:] for d in (d4, d6))
        np.testing.assert_array_equal(a, b)
    with pytest.raises(SystemExit):
        main(["prepare-d4", str(src), str(d6), "--level", "0", "--overwrite"])


def test_mean_preserves_subinteger_scores(tmp_path):
    maps = np.random.default_rng(1).integers(0, 256, (4, 45, 97), dtype=np.uint8)
    paths = [tmp_path / f"{i}.tif" for i in range(4)]
    for path, x in zip(paths, maps):
        tifffile.imwrite(path, x)
    out = tmp_path / "avg.tif"
    assert main(["mean", "--smooth", *map(str, paths), str(out)]) == 0
    a = tifffile.imread(out)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, gaussian_filter(maps.mean(0, dtype=np.float32), 5))


@pytest.mark.parametrize(
    "preset,n_runs",
    [
        ("center", 1),
        ("pair", 2),
        ("d4", 4),
        ("d6", 6),
        ("smoothed", 6),
        ("adaptive", 14),
    ],
)
def test_one_checkpoint(tmp_path, monkeypatch, preset, n_runs):
    weights = tmp_path / "weights.pth"
    weights.touch()
    volume = np.full((90, 32, 45), 128, np.uint8)
    source = write_input_zarr(tmp_path / "raw.zarr", volume, {})
    out = tmp_path / "score.tif"
    calls = []

    def stub(checkpoints, device):
        assert checkpoints == [weights]

        def predict(data, roi, direction):
            assert direction == "forward"
            calls.append(1)
            yield data[10]

        return predict

    monkeypatch.setattr(detect, "villa_runner", stub)
    assert (
        main(
            [
                "detect",
                str(source),
                str(weights),
                str(out),
                "--level",
                "0",
                "--preset",
                preset,
            ]
        )
        == 0
    )
    np.testing.assert_allclose(tifffile.imread(out), 128 / 255)
    assert len(calls) == n_runs


def test_metrics_on_unequal_tie_groups(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments" / "progress")
    )
    from score import metrics

    y = np.array([1, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    for score in (
        np.array([2, 3, 2, 1, 1, 2, 3, 3, 2]),
        np.ones(9),
        y.astype(int),
        1 - y,
    ):
        # Direct pair enumeration is independent of the histogram implementation.
        a, b = score[y, None], score[None, ~y]
        auc = (a > b).mean() + 0.5 * (a == b).mean()
        ap = np.mean([y[score >= cutoff].mean() for cutoff in score[y]])
        np.testing.assert_allclose(metrics(y, score), [auc, ap])


def test_region_selection_has_context_and_excludes_pilots(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments" / "progress")
    )
    from regions import select_regions

    mask = np.ones((128 * 13 + 1, 128 * 15 + 9), bool)
    ink = np.zeros_like(mask)
    ink[::2] = True
    pilot = [[128, 128]]
    regions = select_regions(mask, ink, pilot)
    assert regions and regions == select_regions(mask, ink, pilot)
    assert select_regions(mask, ~mask, pilot) == []
    for i, (y, x) in enumerate(regions):
        assert 128 <= y <= mask.shape[0] - 512 and 128 <= x <= mask.shape[1] - 512
        assert y % 128 == x % 128 == 0
        for a, b in pilot + regions[:i]:
            assert max(abs(y - a), abs(x - b)) >= 640
