"""Deterministic seeded property and adversarial invariant tests for the Python layer."""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import DATA, grid, write_segy

import segyrs


def _run_property(
    check: Callable[[np.random.Generator, int], None],
    *,
    trials: int = 32,
    seed: int = 0x5E97_1A01,
) -> None:
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        try:
            check(rng, trial)
        except Exception as exc:
            exc.add_note(f"invariant failed on seed={seed:#x}, trial={trial}")
            raise


def _ro(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


# ---- 1. Shape, coordinate, dtype, selection & immutability invariants -------


def test_reversed_vertical_slice_coords_samples_and_minetypes() -> None:
    vol = segyrs.open(DATA / "small.sgy")
    full = vol.numpy()
    times = vol.coords["time"]
    ns = vol.sizes["time"]

    for sl in (
        slice(None, None, -1),
        slice(None, None, -2),
        slice(ns - 2, None, -2),
        slice(10, 0, -1),
        slice(10, 2, -3),
        slice(0, None, -1),
    ):
        sub = vol.isel(time=sl)
        expect_t = times[sl]
        expect_arr = full[..., sl]
        assert sub.sizes["time"] == len(expect_t)
        assert len(sub.coords["time"]) == sub.sizes["time"]
        np.testing.assert_array_equal(sub.coords["time"], expect_t)
        np.testing.assert_array_equal(sub.numpy(), expect_arr)
        assert sub.shape == expect_arr.shape
        assert sub.nbytes == expect_arr.nbytes

        # Reversed time axes with >= 2 samples are strictly decreasing and must be rejected
        # cleanly by __minetypes__ rather than producing empty sample coords.
        if len(expect_t) >= 2:
            with pytest.raises(segyrs.SegyrsValueError, match="samples"):
                sub.__minetypes__()


def test_empty_vertical_and_trace_selections_never_crash() -> None:
    vol = segyrs.open(DATA / "small.sgy")
    for sub in (
        vol.isel(time=[]),
        vol.isel(time=np.array([], dtype=np.int64)),
        vol.isel(time=slice(0, 0)),
        vol.sel(time=[]),
        vol.isel(time=slice(5, 2)),
    ):
        assert sub.sizes["time"] == 0
        assert len(sub.coords["time"]) == 0
        arr = sub.numpy()
        assert arr.shape == sub.shape == (5, 5, 0)
        assert arr.dtype == vol.dtype
        assert sub.nbytes == 0

    empty_il = vol.isel(inline=[])
    assert empty_il.shape == (0, 5, 50)
    assert len(empty_il.coords["inline"]) == 0
    assert empty_il.numpy().shape == (0, 5, 50)


def test_cached_vertical_axis_is_immutable() -> None:
    vol = segyrs.open(DATA / "small.sgy")
    t = vol.coords["time"]
    assert not t.flags.writeable
    with pytest.raises(ValueError):
        t[0] = -999
    sub = vol.isel(time=slice(1, 10))
    assert not sub.coords["time"].flags.writeable
    with pytest.raises(ValueError):
        sub.coords["time"][0] = -999
    assert int(vol.coords["time"][0]) == 0


def test_prop_shape_coords_dtype_selection_invariants(tmp_path: Path) -> None:
    def check(rng: np.random.Generator, trial: int) -> None:
        nil = int(rng.integers(2, 6))
        nxl = int(rng.integers(2, 6))
        ns = int(rng.integers(3, 12))
        dt = int(rng.integers(500, 4001))
        samples, il, xl = grid(nil, nxl, ns=ns)
        samples = rng.uniform(-50.0, 50.0, size=samples.shape).astype(np.float32)
        path = write_segy(
            tmp_path / f"sel_{trial}.sgy",
            samples,
            fmt=5,
            inline=il,
            crossline=xl,
            dt=dt,
        )
        vol = segyrs.open(path)
        ref = samples.reshape(nil, nxl, ns)
        ref_t = vol.coords["time"].copy()
        ref_il = vol.coords["inline"].copy()
        ref_xl = vol.coords["crossline"].copy()

        # Generate a mix of positive-step, negative-step, list, and empty slices.
        kind = trial % 4
        if kind == 0:
            step = -int(rng.integers(1, 3))
            t_sel: object = slice(None, None, step)
            il_sel: object = slice(None, None, -1)
            xl_sel: object = slice(0, nxl)
        elif kind == 1:
            t_sel = []
            il_sel = slice(0, nil)
            xl_sel = slice(0, nxl)
        elif kind == 2:
            t_idx = rng.integers(0, ns, size=int(rng.integers(1, ns + 1)))
            t_sel = t_idx
            il_sel = rng.integers(0, nil, size=int(rng.integers(1, nil + 1)))
            xl_sel = slice(None, None, 2)
        else:
            start = int(rng.integers(0, ns))
            t_sel = slice(start, None, -1)
            il_sel = int(rng.integers(0, nil))
            xl_sel = slice(None, None, -1)

        sub = vol.isel(inline=il_sel, crossline=xl_sel, time=t_sel)
        arr = sub.numpy()
        assert arr.shape == sub.shape
        assert arr.dtype == sub.dtype
        assert sub.nbytes == arr.nbytes
        for d in sub.dims:
            assert len(sub.coords[d]) == sub.sizes[d]

        # Compare against NumPy reference indexing.
        if isinstance(il_sel, np.ndarray) and isinstance(t_sel, np.ndarray):
            expect = ref[il_sel][:, xl_sel][..., t_sel]
        else:
            expect = ref[il_sel, xl_sel, t_sel]
        np.testing.assert_array_equal(arr, expect)
        if "time" in sub.dims:
            np.testing.assert_array_equal(sub.coords["time"], ref_t[t_sel])
        if "inline" in sub.dims:
            np.testing.assert_array_equal(sub.coords["inline"], ref_il[il_sel])
        if "crossline" in sub.dims:
            np.testing.assert_array_equal(sub.coords["crossline"], ref_xl[xl_sel])

    _run_property(check, trials=32, seed=0x5E97_1A02)


# ---- 2. Whole-file guard invariant ------------------------------------------


def test_vertical_selection_clears_root_and_blocks_whole_file_ops(tmp_path: Path) -> None:
    vol = segyrs.open(DATA / "small.sgy")
    assert vol._root is True

    for sub in (
        vol.isel(time=slice(0, 10)),
        vol.isel(time=slice(None)),
        vol.sel(time=slice(0, 16000)),
        vol.isel(time=0),
    ):
        assert sub._root is False
        with pytest.raises(ValueError, match="whole files"):
            sub.resort(tmp_path / "resorted.sgy")
        with pytest.raises(ValueError, match="whole files"):
            segyrs.concat([sub], tmp_path / "concat.sgy")
        with pytest.raises(ValueError, match="whole file"):
            sub.to_zarr(tmp_path / "out.zarr")
        with pytest.raises(ValueError, match="trace="):
            sub.isel_points(trace=[0])


# ---- 3. sel exact & nearest invariants --------------------------------------


def test_sel_exact_never_truncates_floats_or_crashes_on_non_i32(segy) -> None:
    samples, il, xl = grid(3, 4, ns=4)
    # Shuffle traces so geometry is unstructured -> (trace, time) -> _filter_traces path.
    order = np.array([5, 0, 11, 2, 8, 1, 9, 4, 10, 3, 7, 6])
    path = segy("shuffled.sgy", samples[order], inline=il[order], crossline=xl[order])
    vol = segyrs.open(path)
    assert vol.dims == ("trace", "time")

    # Fractional floats must never truncate to (1, 10).
    with pytest.raises(KeyError):
        vol.sel(inline=1.5, crossline=10.5)
    with pytest.raises(KeyError):
        vol.sel(inline=1.9, crossline=10)
    with pytest.raises(KeyError):
        vol.sel(inline=1, crossline=10.1)

    # NaN, +/-inf, and out-of-i32 integers raise KeyError cleanly (no OverflowError/ValueError).
    for bad_il, bad_xl in (
        (float("nan"), 10),
        (1, float("nan")),
        (float("inf"), 10),
        (float("-inf"), 10),
        (10**20, 10),
        (-(10**20), 10),
        (1, 2**31),
        (-(2**31) - 1, 10),
    ):
        with pytest.raises(KeyError):
            vol.sel(inline=bad_il, crossline=bad_xl)

    # Exact whole floats still match the exact integer trace.
    hit = vol.sel(inline=1.0, crossline=10.0)
    assert hit.shape == (1, 4)
    np.testing.assert_array_equal(hit.numpy()[0], samples[0])


def test_sel_nearest_no_int32_overflow_and_array_keys_on_traces(segy) -> None:
    lo = -(2**31)
    hi = 2**31 - 1

    # Grid volume with int32 labels starting at -2**31 (compact span so geometry is valid).
    # In int32 arithmetic, abs(int32(-2**31) - 0) wraps to -2**31 and wrongly beats -2**31 + 2.
    il = np.repeat(np.array([lo, lo + 1, lo + 2], dtype=np.int32), 2)
    xl = np.tile(np.array([10, 20], dtype=np.int32), 3)
    samples = np.arange(18, dtype=np.float32).reshape(6, 3)
    gvol = segyrs.open(segy("extreme_grid_lo.sgy", samples, inline=il, crossline=xl))
    assert gvol.dims == ("inline", "crossline", "time")

    assert int(gvol.sel(inline=0, method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=np.int32(0), method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=100, method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=hi, method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=lo, method="nearest").coords["inline"]) == lo
    assert int(gvol.sel(inline=lo + 0.4, method="nearest").coords["inline"]) == lo
    assert int(gvol.sel(inline=lo + 1.6, method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=10**20, method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=-(10**20), method="nearest").coords["inline"]) == lo
    assert int(gvol.sel(inline=float("inf"), method="nearest").coords["inline"]) == lo + 2
    assert int(gvol.sel(inline=float("-inf"), method="nearest").coords["inline"]) == lo
    with pytest.raises(KeyError):
        gvol.sel(inline=float("nan"), method="nearest")

    # Also verify upper int32 extreme [2**31 - 3, 2**31 - 2, 2**31 - 1].
    il_hi = np.repeat(np.array([hi - 2, hi - 1, hi], dtype=np.int32), 2)
    gvol_hi = segyrs.open(segy("extreme_grid_hi.sgy", samples, inline=il_hi, crossline=xl))
    assert int(gvol_hi.sel(inline=np.int32(-100), method="nearest").coords["inline"]) == hi - 2
    assert int(gvol_hi.sel(inline=lo, method="nearest").coords["inline"]) == hi - 2
    assert int(gvol_hi.sel(inline=hi, method="nearest").coords["inline"]) == hi

    # Unstructured (trace, time) volume with extreme int32 labels + array nearest keys.
    order = np.array([4, 1, 5, 0, 3, 2])
    tvol = segyrs.open(
        segy("extreme_traces.sgy", samples[order], inline=il[order], crossline=xl[order])
    )
    assert tvol.dims == ("trace", "time")

    near_zero = tvol.sel(inline=np.int32(0), method="nearest")
    assert set(near_zero.coords["inline"].tolist()) == {lo + 2}
    near_lo = tvol.sel(inline=lo - 5, method="nearest")
    assert set(near_lo.coords["inline"].tolist()) == {lo}
    near_many = tvol.sel(inline=[lo - 2, 0], method="nearest")
    assert set(near_many.coords["inline"].tolist()) == {lo, lo + 2}
    assert near_many.sizes["trace"] == 4

    # Invalid method must be rejected consistently across scalar, slice, and list keys.
    for vol in (gvol, tvol):
        for key in (lo, slice(lo, lo + 2), [lo], []):
            with pytest.raises(ValueError, match="method"):
                vol.sel(inline=key, method="bogus")


# ---- 4. Endian & binary_header revision invariant ---------------------------


@pytest.mark.parametrize("endian", ["big", "little", "pairwise"])
def test_binary_header_revision_matches_attrs_across_endians(tmp_path: Path, endian: str) -> None:
    data = np.arange(2 * 3 * 5, dtype=np.float32).reshape(2, 3, 5)
    out = tmp_path / f"rev_{endian}.sgy"
    segyrs.create(
        out,
        data,
        sample_format="ieee_float32",
        sample_interval_us=2000,
        endian=endian,
        sync=False,
    )
    vol = segyrs.open(out)
    bh = vol.binary_header
    expected_rev, exp_maj, exp_min = ("1", 1, 0) if endian == "big" else ("2.1", 2, 1)
    assert vol.attrs["source_endian"] == endian
    assert vol.attrs["revision"] == expected_rev
    assert (bh["revision_major"], bh["revision_minor"]) == (exp_maj, exp_min)
    assert bh["sample_interval"] == vol.attrs["sample_interval_us"] == 2000
    assert bh["n_samples"] == vol.attrs["n_samples"] == 5
    assert bh["format_code"] == vol.attrs["binary_format_code"] == 5
    np.testing.assert_array_equal(vol.numpy(), data)


# ---- 5. Integer-safety invariants for isel / create / edit ------------------


def test_isel_and_isel_points_reject_uint64_wraparound_and_bad_bools() -> None:
    vol = segyrs.open(DATA / "small.sgy")
    u64_max = np.array([2**64 - 1], dtype=np.uint64)
    u64_wrap = np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64)
    u64_edge = np.array([2**63], dtype=np.uint64)

    for bad in (u64_max, u64_wrap, u64_edge):
        with pytest.raises(IndexError):
            vol.isel(inline=bad)
        with pytest.raises(IndexError):
            vol.isel(time=bad)
        with pytest.raises(IndexError):
            vol.isel_points(trace=bad)
        with pytest.raises(IndexError):
            vol.isel_points(inline=bad, crossline=np.array([0] * len(bad)))

    # Valid small uint64 indices still work.
    np.testing.assert_array_equal(
        vol.isel(inline=np.array([0, 2], dtype=np.uint64)).coords["inline"],
        vol.coords["inline"][[0, 2]],
    )

    # Scalar bool is rejected by isel; bool arrays are rejected by isel_points;
    # documented boolean masks of exact length still work in isel.
    with pytest.raises(TypeError):
        vol.isel(inline=True)
    with pytest.raises(TypeError):
        vol.isel_points(trace=[True, False])
    with pytest.raises(TypeError):
        vol.isel_points(inline=[True, False, True, False, True], crossline=[0, 1, 2, 3, 4])
    mask = np.array([True, False, True, False, True])
    np.testing.assert_array_equal(vol.isel(inline=mask).coords["inline"], [1, 3, 5])
    with pytest.raises(IndexError):
        vol.isel(inline=np.array([True, False]))


def test_create_and_edit_integer_safety_invariants(tmp_path: Path) -> None:
    data = np.zeros((2, 4), np.float32)

    # sample_interval_us rejects bool and non-finite floats without writing a file.
    for bad_dt, exc_type in (
        (True, TypeError),
        (False, TypeError),
        (np.bool_(True), TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
    ):
        dest = tmp_path / "bad_dt.sgy"
        with pytest.raises(exc_type):
            segyrs.create(
                dest,
                data,
                sample_format="ieee_float32",
                sample_interval_us=bad_dt,  # type: ignore[arg-type]
                sync=False,
            )
        assert not dest.exists()

    # uint64 values >= 2**63 must raise HeaderValueError, never wrap to -1.
    dest_u64 = tmp_path / "u64_hdr.sgy"
    with pytest.raises(segyrs.HeaderValueError):
        segyrs.create(
            dest_u64,
            data,
            sample_format="ieee_float32",
            sample_interval_us=2000,
            headers={"cdp": np.array([1, 2**64 - 1], dtype=np.uint64)},
            sync=False,
        )
    assert not dest_u64.exists()

    # Out-of-range / float / bool scalars in create must raise HeaderValueError.
    for bad_scalar in (70000, -40000, np.uint64(2**64 - 1), 10.5):
        dest_sc = tmp_path / "bad_sc.sgy"
        with pytest.raises(segyrs.HeaderValueError):
            segyrs.create(
                dest_sc,
                data,
                sample_format="ieee_float32",
                sample_interval_us=2000,
                headers={"cdp_x": [1.5, 2.5], "scalco": bad_scalar},
                sync=False,
            )
        assert not dest_sc.exists()

    # In-place Editor must also reject uint64 wraparound, bad scalars, and bad trace indices
    # without modifying a single byte of the file.
    path = tmp_path / "edit_safe.sgy"
    shutil.copy(DATA / "small.sgy", path)
    before = path.read_bytes()
    with segyrs.edit(path) as ed:
        with pytest.raises(segyrs.HeaderValueError):
            ed.set_header("cdp", np.uint64(2**64 - 1), traces=[0])
        for bad_scalar in (70000, -40000, np.uint64(2**64 - 1), 10.5, True):
            with pytest.raises(segyrs.HeaderValueError):
                ed.set_header("cdp_x", [10.0], traces=[0], scalars=bad_scalar)
        with pytest.raises(IndexError):
            ed.set_header("cdp", [1], traces=np.array([2**64 - 1], dtype=np.uint64))
        with pytest.raises(TypeError):
            ed.set_header("cdp", [1], traces=[True])
        with pytest.raises(TypeError):
            ed.set_header("cdp", [1], traces=[1.5])
    assert path.read_bytes() == before


# ---- 6. __minetypes__ protocol v1 invariants --------------------------------


def test_protocol_extreme_i32_dead_coords_nonfinite_us_and_depth(tmp_path: Path) -> None:
    lo_i32 = -(2**31)
    n_tr, ns = 3, 4
    data = _ro(np.arange(n_tr * ns, dtype=np.float32).reshape(n_tr, ns))
    mask = _ro(np.array([True, False, True], dtype=bool))
    src_xyz = _ro(
        np.array(
            [[float(lo_i32), 100.0, -10.0], [np.nan, np.nan, np.nan], [250.0, 200.0, -5.0]],
            dtype=np.float64,
        )
    )
    rcv_xyz = _ro(
        np.array(
            [[100.0, float(lo_i32), 0.0], [np.nan, np.inf, np.nan], [300.0, 400.0, 0.0]],
            dtype=np.float64,
        )
    )
    spec = {
        "protocol": 1,
        "kind": "prestack_volume",
        "layout": "traces",
        "columns": {},
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": "m",
        "data": data,
        "inlines": _ro(np.array([lo_i32, lo_i32, lo_i32 + 2], dtype=np.int64)),
        "crosslines": _ro(np.array([10, 10, 20], dtype=np.int64)),
        "offsets": _ro(np.array([float(lo_i32), 0.0, 100.0], dtype=np.float64)),
        "samples": _ro(np.array([0.0, 2000.0, 4000.0, 6000.0], dtype=np.float64)),
        "trace_mask": mask,
        "affine": None,
        "cdp_x": _ro(np.array([float(lo_i32), np.nan, 500.0], dtype=np.float64)),
        "cdp_y": _ro(np.array([1000.0, np.nan, float(lo_i32)], dtype=np.float64)),
        "source_coords": src_xyz,
        "receiver_coords": rcv_xyz,
        "vertical_domain": "time",
        "sample_unit": "us",
        "attrs": {},
    }

    out = tmp_path / "proto_extreme.sgy"
    segyrs.create(out, spec, sample_format="ieee_float32", sync=False)
    vol = segyrs.open(out, dead_trace="trace_id")
    np.testing.assert_array_equal(vol.numpy(), data)
    np.testing.assert_array_equal(vol.coords["trace_mask"], mask)
    np.testing.assert_array_equal(vol.coords["inline"], [lo_i32, lo_i32, lo_i32 + 2])
    np.testing.assert_array_equal(vol.coords["offset"], [lo_i32, 0, 100])
    assert vol.coords["cdp_x"][0] == float(lo_i32)
    assert vol.coords["cdp_y"][2] == float(lo_i32)
    assert vol.coords["source_x"][0] == float(lo_i32)
    assert vol.coords["group_y"][0] == float(lo_i32)

    # Round-trip back through __minetypes__ -> create -> open.
    back_spec = vol.__minetypes__()
    out2 = tmp_path / "proto_extreme_2.sgy"
    segyrs.create(out2, back_spec, sample_format="ieee_float32", sync=False)
    vol2 = segyrs.open(out2, dead_trace="trace_id")
    np.testing.assert_array_equal(vol2.numpy(), data)
    np.testing.assert_array_equal(vol2.coords["trace_mask"], mask)
    np.testing.assert_array_equal(vol2.coords["cdp_x"][mask], vol.coords["cdp_x"][mask])

    # Non-finite or bool sample_interval_us raises SegyrsValueError cleanly (no OverflowError).
    one_sample = {
        **spec,
        "data": _ro(data[:, :1]),
        "samples": _ro(np.array([0.0], dtype=np.float64)),
    }
    for bad_dt in (float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)):
        with pytest.raises(segyrs.SegyrsValueError, match="sample_interval_us"):
            segyrs.create(
                tmp_path / "bad_proto_dt.sgy",
                one_sample,
                sample_format="ieee_float32",
                sample_interval_us=bad_dt,  # type: ignore[arg-type]
                sync=False,
            )

    # depth=True volumes cannot be silently exported as time in microseconds.
    depth_vol = segyrs.open(DATA / "small.sgy", depth=True)
    with pytest.raises(segyrs.SegyrsValueError, match="vertical_domain"):
        depth_vol.__minetypes__()


def test_prop_protocol_roundtrip_with_dead_traces_and_coords(tmp_path: Path) -> None:
    def check(rng: np.random.Generator, trial: int) -> None:
        n_tr = int(rng.integers(3, 9))
        ns = int(rng.integers(2, 8))
        dt = int(rng.integers(500, 4001))
        data = _ro(rng.uniform(-100.0, 100.0, size=(n_tr, ns)).astype(np.float32))
        mask = np.ones(n_tr, dtype=bool)
        dead_idx = int(rng.integers(0, n_tr))
        mask[dead_idx] = False
        mask_ro = _ro(mask)

        cdp_x = rng.integers(-10_000, 10_000, size=n_tr).astype(np.float64) / 10.0
        cdp_y = rng.integers(-10_000, 10_000, size=n_tr).astype(np.float64) / 10.0
        src = rng.integers(-5_000, 5_000, size=(n_tr, 3)).astype(np.float64) / 10.0
        rcv = rng.integers(-5_000, 5_000, size=(n_tr, 3)).astype(np.float64) / 10.0
        cdp_x[dead_idx] = np.nan
        cdp_y[dead_idx] = np.nan
        src[dead_idx] = np.nan
        rcv[dead_idx] = np.nan

        il = rng.integers(1, 5, size=n_tr, dtype=np.int64)
        xl = rng.integers(10, 15, size=n_tr, dtype=np.int64)
        off = rng.integers(0, 500, size=n_tr, dtype=np.int64).astype(np.float64)
        # Keep unstructured fold so layout stays ("trace", "time").
        il[0], il[1], il[2] = 1, 1, 9
        xl[0], xl[1], xl[2] = 10, 10, 99
        off[0], off[1] = 50.0, 100.0

        spec = {
            "protocol": 1,
            "kind": "prestack_volume",
            "layout": "traces",
            "columns": {},
            "units": {},
            "categories": {},
            "crs": None,
            "length_unit": "m",
            "data": data,
            "inlines": _ro(il),
            "crosslines": _ro(xl),
            "offsets": _ro(off),
            "samples": _ro(np.arange(ns, dtype=np.float64) * dt),
            "trace_mask": mask_ro,
            "affine": None,
            "cdp_x": _ro(cdp_x),
            "cdp_y": _ro(cdp_y),
            "source_coords": _ro(src),
            "receiver_coords": _ro(rcv),
            "vertical_domain": "time",
            "sample_unit": "us",
            "attrs": {},
        }
        out = tmp_path / f"rt_{trial}.sgy"
        segyrs.create(out, spec, sample_format="ieee_float32", sync=False)
        vol = segyrs.open(out, dead_trace="trace_id")
        produced = vol.__minetypes__()
        np.testing.assert_array_equal(produced["data"], data)
        np.testing.assert_array_equal(produced["trace_mask"], mask)
        np.testing.assert_allclose(produced["cdp_x"][mask], cdp_x[mask])
        np.testing.assert_allclose(produced["cdp_y"][mask], cdp_y[mask])
        np.testing.assert_allclose(produced["source_coords"][mask], src[mask])
        np.testing.assert_allclose(produced["receiver_coords"][mask], rcv[mask])

    _run_property(check, trials=20, seed=0x5E97_1A03)


# ---- 7. slice_horizon adversarial & property invariants ---------------------


def test_slice_horizon_extreme_values_no_warnings_or_ub() -> None:
    vol = segyrs.open(DATA / "small.sgy")
    horizon = np.full((5, 5), 40_000.0, dtype=np.float64)
    extremes = [
        np.nan,
        np.inf,
        -np.inf,
        1e30,
        -1e30,
        1e100,
        -1e100,
        float(2**63),
        -float(2**63),
    ]
    for i, val in enumerate(extremes):
        horizon.ravel()[i] = val

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values, valid = vol.slice_horizon(horizon, above=2, below=2)

    assert values.shape == valid.shape == (5, 5, 5)
    for i in range(len(extremes)):
        r, c = divmod(i, 5)
        assert not valid[r, c].any(), f"extreme {extremes[i]!r} unexpectedly valid"
        np.testing.assert_array_equal(values[r, c], np.zeros(5, dtype=vol.dtype))

    # Remaining valid picks at 40_000 us (sample index 10) must be exact.
    full = vol.numpy()
    assert valid[2, 2].all()
    np.testing.assert_array_equal(values[2, 2], full[2, 2, 8:13])


def test_prop_slice_horizon_mask_and_values_match_oracle(tmp_path: Path) -> None:
    def check(rng: np.random.Generator, trial: int) -> None:
        nil = int(rng.integers(2, 5))
        nxl = int(rng.integers(2, 5))
        ns = int(rng.integers(4, 12))
        dt = int(rng.integers(1000, 4001))
        samples, il, xl = grid(nil, nxl, ns=ns)
        samples = rng.uniform(-100.0, 100.0, size=samples.shape).astype(np.float32)
        path = write_segy(
            tmp_path / f"hor_{trial}.sgy",
            samples,
            fmt=5,
            inline=il,
            crossline=xl,
            dt=dt,
        )
        vol = segyrs.open(path)
        full = vol.numpy()
        t0 = float(vol.coords["time"][0])
        above = int(rng.integers(0, 4))
        below = int(rng.integers(0, 4))

        horizon = t0 + rng.integers(-2, ns + 3, size=(nil, nxl)).astype(np.float64) * dt
        # Inject adversarial picks.
        horizon[0, 0] = rng.choice([np.nan, np.inf, -np.inf, 1e30, -1e30])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values, valid = vol.slice_horizon(horizon, above=above, below=below)

        width = above + 1 + below
        assert values.shape == valid.shape == (nil, nxl, width)
        for i in range(nil):
            for j in range(nxl):
                h = horizon[i, j]
                pos = (h - t0) / dt
                is_ok = np.isfinite(pos) and abs(pos) < float(1 << 62)
                center = int(np.rint(pos)) if is_ok else None
                in_trace = center is not None and 0 <= center < ns
                for k in range(width):
                    s = (center - above + k) if in_trace else None
                    if s is not None and 0 <= s < ns:
                        assert valid[i, j, k]
                        assert values[i, j, k] == full[i, j, s]
                    else:
                        assert not valid[i, j, k]
                        assert values[i, j, k] == 0.0

    _run_property(check, trials=24, seed=0x5E97_1A04)


def test_budget_rejects_bool_and_negative_int(tmp_path: Path) -> None:
    """INV-3.5: bool is not accepted as a 1-byte budget; negative ints report bytes."""
    samples, il, xl = grid(2, 2, ns=4)
    path = write_segy(tmp_path / "b.sgy", samples, fmt=5, inline=il, crossline=xl)
    vol = segyrs.open(path)
    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="not bool"):
            vol.__minetypes__(budget=bad_bool)
        with pytest.raises(TypeError, match="not bool"):
            vol.to_regular(budget=bad_bool)
    for neg in (-1, -5, -(1 << 100)):
        with pytest.raises(ValueError, match="positive number of bytes"):
            vol.__minetypes__(budget=neg)


# ---- 8. Conservation & algebraic invariants ---------------------------------


def test_prop_stats_rms_clip_and_to_regular_invariants(tmp_path: Path) -> None:
    def check(rng: np.random.Generator, trial: int) -> None:
        nil = int(rng.integers(2, 5))
        nxl = int(rng.integers(2, 5))
        ns = int(rng.integers(4, 12))
        n_full = nil * nxl
        samples, il, xl = grid(nil, nxl, ns=ns)
        samples = rng.uniform(-200.0, 200.0, size=samples.shape).astype(np.float32)

        # Optionally drop 1-2 traces and shuffle to exercise sparse/unsorted to_regular.
        drop = int(rng.integers(0, min(3, n_full - 2)))
        keep = rng.choice(n_full, size=n_full - drop, replace=False)
        path = write_segy(
            tmp_path / f"alg_{trial}.sgy",
            samples[keep],
            fmt=5,
            inline=il[keep],
            crossline=xl[keep],
        )
        vol = segyrs.open(path)
        arr = vol.numpy().astype(np.float64)

        # stats() invariants
        st = vol.stats()
        assert st["count"] == (n_full - drop) * ns
        assert st["nan"] == 0
        assert st["infinite"] == 0
        assert st["min"] <= st["mean"] <= st["max"]
        assert st["std"] >= 0.0
        assert st["variance"] >= 0.0
        assert st["rms"] >= 0.0
        assert st["std"] ** 2 == pytest.approx(st["variance"], rel=1e-6, abs=1e-9)
        assert st["mean"] == pytest.approx(float(arr.mean()), rel=1e-6, abs=1e-6)
        assert st["rms"] == pytest.approx(float(np.sqrt(np.mean(arr**2))), rel=1e-6, abs=1e-6)

        # rms() invariants
        trace_rms = vol.rms()
        assert trace_rms.shape == vol._traces.shape
        assert np.all(trace_rms >= 0.0)
        np.testing.assert_allclose(trace_rms, np.sqrt(np.mean(arr**2, axis=-1)), rtol=1e-6)

        # clip() range & idempotency invariants
        lo = float(np.float32(rng.uniform(-120.0, -5.0)))
        hi = float(np.float32(rng.uniform(5.0, 120.0)))
        clip_path = tmp_path / f"clip_{trial}.sgy"
        changed = vol.clip(lo, hi, clip_path, sync=False)
        clipped_vol = segyrs.open(clip_path)
        clipped = clipped_vol.numpy()
        finite = np.isfinite(clipped)
        assert np.all((clipped[finite] >= np.float32(lo)) & (clipped[finite] <= np.float32(hi)))
        raw_arr = vol.numpy()
        expect_changed = int(((raw_arr < np.float32(lo)) | (raw_arr > np.float32(hi))).sum())
        assert changed == expect_changed
        np.testing.assert_array_equal(clipped, np.clip(raw_arr, np.float32(lo), np.float32(hi)))

        # Second clip with the same bounds must change 0 samples and be byte-identical.
        clip2_path = tmp_path / f"clip2_{trial}.sgy"
        assert clipped_vol.clip(lo, hi, clip2_path, sync=False) == 0
        assert clip2_path.read_bytes() == clip_path.read_bytes()

        # to_regular() conservation invariant: every live trace preserved at its (il, xl) slot.
        fill = -777.0
        reg_data, reg_mask, reg_coords = vol.to_regular(fill=fill)
        assert int(reg_mask.sum()) == len(keep)
        il_index = {int(v): i for i, v in enumerate(reg_coords["inline"])}
        xl_index = {int(v): j for j, v in enumerate(reg_coords["crossline"])}
        seen = set()
        for idx in keep:
            ii = il_index[int(il[idx])]
            jj = xl_index[int(xl[idx])]
            seen.add((ii, jj))
            assert reg_mask[ii, jj]
            np.testing.assert_array_equal(reg_data[ii, jj], samples[idx])
        for ii in range(reg_mask.shape[0]):
            for jj in range(reg_mask.shape[1]):
                if (ii, jj) not in seen:
                    assert not reg_mask[ii, jj]
                    np.testing.assert_array_equal(
                        reg_data[ii, jj], np.full(ns, fill, dtype=np.float32)
                    )

    _run_property(check, trials=20, seed=0x5E97_1A05)
