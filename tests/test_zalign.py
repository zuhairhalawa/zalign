import numpy as np
import pytest

from zalign.estimate import FieldParams, estimate_field
from zalign.resample import INPUT_Z, OUTPUT_Z, centered_slice, pool_21, sample_layers


def official_pool(vol):
    """villa prepare_9um_isotropic_input, written out."""
    z0, z1 = centered_slice(vol.shape[0], INPUT_Z)
    blk = vol[z0:z1].astype(np.float32)
    return np.rint(blk.reshape(OUTPUT_Z, 4, *vol.shape[1:]).mean(axis=1)).astype(np.uint8)


def sheet_stack(Z=109, H=256, W=320, amp=6.0, seed=0):
    """A bright sheet whose depth moves smoothly across the segment, plus noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    depth = (Z - 1) / 2 + amp * np.sin(xx / 60.0) * np.cos(yy / 80.0)
    z = np.arange(Z)[:, None, None]
    vol = 80 + 70 * np.exp(-0.5 * ((z - depth[None]) / 4.0) ** 2)
    vol += rng.normal(0, 6, vol.shape)
    return np.clip(vol, 1, 255).astype(np.uint8), depth - (Z - 1) / 2


def test_zero_shift_matches_official_pool():
    vol, _ = sheet_stack()
    assert np.array_equal(pool_21(vol), official_pool(vol))
    zero = np.zeros(vol.shape[1:], np.float32)
    assert np.array_equal(pool_21(vol, zero), official_pool(vol))


def test_integer_shift_is_a_slice():
    vol, _ = sheet_stack()
    z = np.arange(10, 20, dtype=np.float32)
    out = sample_layers(vol, z, np.full(vol.shape[1:], 3.0, np.float32))
    assert np.array_equal(out.astype(np.uint8), vol[13:23])


def test_field_recovers_sheet_depth():
    vol, truth = sheet_stack()
    f = estimate_field(vol, FieldParams())
    err = np.abs(f.shift - truth)[16:-16, 16:-16]
    assert np.median(err) < 0.75
    assert np.percentile(err, 95) < 2.0


def test_alignment_flattens_the_sheet():
    vol, truth = sheet_stack()
    f = estimate_field(vol, FieldParams())
    before = official_pool(vol).astype(float)
    after = pool_21(vol, f.shift).astype(float)
    # after alignment the brightest pooled layer is the same everywhere
    spread_before = before.argmax(axis=0)[16:-16, 16:-16].std()
    spread_after = after.argmax(axis=0)[16:-16, 16:-16].std()
    assert spread_after < 0.5 * spread_before


def test_too_few_layers_raises():
    with pytest.raises(ValueError):
        pool_21(np.zeros((40, 8, 8), np.uint8))


def test_mean_command(tmp_path):
    import tifffile
    from zalign.cli import main
    a = np.full((4, 5), 100, np.uint8)
    b = np.full((4, 5), 151, np.uint8)
    tifffile.imwrite(tmp_path / "a.tif", a)
    tifffile.imwrite(tmp_path / "b.tif", b)
    assert main(["mean", str(tmp_path / "a.tif"), str(tmp_path / "b.tif"), str(tmp_path / "m.tif")]) == 0
    m = tifffile.imread(tmp_path / "m.tif")
    assert m.dtype == np.uint8 and np.all(m == 126)  # rint(125.5) rounds half to even


def test_prepare_d6_matches_single_runs(tmp_path):
    import zarr
    from zalign.cli import main
    from zalign.io import write_input_zarr
    vol, _ = sheet_stack(H=192, W=224)
    src = tmp_path / "sv.zarr"
    g = zarr.open_group(str(src), mode="w", zarr_format=2)
    g.create_array("2", shape=vol.shape, chunks=vol.shape, dtype=np.uint8)[:] = vol
    assert main(["prepare-d6", str(src), str(tmp_path / "d6")]) == 0
    singles = {"official": ["--mode", "none"], "official_m4": ["--mode", "none", "--extra-shift", "-4"],
               "official_p4": ["--mode", "none", "--extra-shift", "4"], "zalign": [],
               "zalign_m4": ["--extra-shift", "-4"], "zalign_p4": ["--extra-shift", "4"]}
    for name, opts in singles.items():
        one = tmp_path / f"{name}.zarr"
        assert main(["prepare", str(src), str(one), *opts]) == 0
        a = zarr.open_group(str(one), mode="r")["0"][:]
        b = zarr.open_group(str(tmp_path / "d6" / f"{name}.zarr"), mode="r")["0"][:]
        assert a.shape == (OUTPUT_Z,) + vol.shape[1:]
        assert np.array_equal(a, b), name
    assert np.array_equal(zarr.open_group(str(tmp_path / "d6" / "official.zarr"), mode="r")["0"][:],
                          official_pool(vol))


def reference_pool(vol, shift):
    """The original full-stack sampling rule, before streaming the layer pairs."""
    start, stop = centered_slice(vol.shape[0], INPUT_Z)
    planes = sample_layers(vol, np.arange(start, stop, dtype=np.float32), shift)
    grouped = planes.reshape(OUTPUT_Z, 4, *vol.shape[1:])
    return np.rint(grouped.mean(axis=1)).astype(np.uint8)


@pytest.mark.parametrize("depth", [84, 85, 109, 118])
def test_streaming_pool_matches_reference(depth):
    rng = np.random.default_rng(depth)
    vol = rng.integers(0, 256, size=(depth, 29, 70), dtype=np.uint8)[:, :, ::2]
    shift = rng.uniform(-16, 16, size=(29, 70)).astype(np.float32)[:, ::2]
    # Include sub-layer rounding at integer boundaries and sampling past either end.
    shift[0, :8] = [-200, -12, -1.000001, -0.000001, 0, 0.999999, 12, 200]
    expected = reference_pool(vol, shift)
    assert np.array_equal(pool_21(vol, shift, tile=16), expected)
    assert np.array_equal(pool_21(vol, shift), expected)


@pytest.mark.parametrize("depth,offset", [(109, -4), (109, 4), (84, -4), (85, 4), (109, 0.5)])
def test_constant_shift_pool_matches_reference(depth, offset):
    vol = np.random.default_rng(4).integers(0, 256, (depth, 19, 23), dtype=np.uint8)
    shift = np.full(vol.shape[1:], offset, np.float32)
    assert np.array_equal(pool_21(vol, shift, tile=13), reference_pool(vol, shift))
