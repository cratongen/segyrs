"""Seeded property-based regression tests generalizing historical segyrs bug fixes.

Each test runs a deterministic ``numpy.random.Generator`` loop via
:func:`run_property` and cites the commit hash and bug class it generalizes.
"""

from __future__ import annotations

import pickle
import string
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import DATA, write_segy

import segyrs
from segyrs import _fast, _segyrs


def run_property(
    check: Callable[[np.random.Generator, int], None],
    *,
    trials: int = 64,
    seed: int = 0x5E97_B001,
) -> None:
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        try:
            check(rng, trial)
        except Exception as exc:
            exc.add_note(f"property failed on seed={seed:#x}, trial={trial}")
            raise


_ASCII_ALPHABET = tuple(string.ascii_letters + string.digits + "_-")
_UNICODE_TOKENS = (
    "café",
    "dados sísmicos",
    "München",
    "地震データ",
    "кириллица",
    "αβγδ",
    "naïve",
    "São Paulo",
    "ørsted",
)
_NON_SEGY_MAGICS = (
    b"PK\x03\x04",
    b"\x89PNG\r\n\x1a\n",
    b"%PDF-1.7\n",
    b"\x89HDF\r\n\x1a\n",
    b"\x1f\x8b\x08\x00",
    b'{"not": "segy"}',
)
_ERROR_CLASSES = tuple(
    sorted(
        (
            getattr(segyrs, name)
            for name in segyrs.__all__
            if isinstance(getattr(segyrs, name), type)
            and issubclass(getattr(segyrs, name), BaseException)
        ),
        key=lambda cls: cls.__name__,
    )
)


def _random_text(
    rng: np.random.Generator,
    min_len: int = 1,
    max_len: int = 40,
    *,
    allow_unicode: bool = True,
) -> str:
    n = int(rng.integers(min_len, max_len + 1))
    chars = list(rng.choice(_ASCII_ALPHABET, size=n))
    text = "".join(chars)
    if allow_unicode and rng.random() < 0.5:
        tok = str(rng.choice(_UNICODE_TOKENS))
        pos = int(rng.integers(0, len(text) + 1))
        text = f"{text[:pos]} {tok} {text[pos:]}"
    return text


def _random_dirname(rng: np.random.Generator, trial: int) -> str:
    kind = trial % 3
    stem = "".join(rng.choice(_ASCII_ALPHABET, size=int(rng.integers(3, 12))))
    if kind == 0:
        return f"dir_{stem}_{trial}"
    if kind == 1:
        part2 = "".join(rng.choice(_ASCII_ALPHABET, size=int(rng.integers(2, 8))))
        return f"dir {stem} {part2} {trial}"
    tok = str(rng.choice(_UNICODE_TOKENS))
    return f"dir_{tok}_{stem}_{trial}"


def _random_axis_labels(
    rng: np.random.Generator,
    length: int,
    *,
    allow_decreasing: bool = True,
) -> np.ndarray:
    start = int(rng.integers(-500, 5000))
    step = int(rng.integers(1, 25))
    labels = start + np.arange(length, dtype=np.int32) * step
    if allow_decreasing and bool(rng.integers(0, 2)):
        labels = labels[::-1].copy()
    return labels


def _random_samples(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    sample_format: str,
) -> np.ndarray:
    if sample_format == "ieee_float32":
        return rng.uniform(-1000.0, 1000.0, size=shape).astype(np.float32)
    if sample_format == "ibm_float32":
        return rng.integers(-500, 501, size=shape, dtype=np.int32).astype(np.float32)
    if sample_format == "ieee_float64":
        return rng.uniform(-1000.0, 1000.0, size=shape).astype(np.float64)
    if sample_format == "int16":
        return rng.integers(-30_000, 30_001, size=shape, dtype=np.int16)
    if sample_format == "int32":
        return rng.integers(-1_000_000, 1_000_001, size=shape, dtype=np.int32)
    raise AssertionError(f"unexpected sample_format: {sample_format}")


def _read_file_order_samples(path: Path) -> np.ndarray:
    f = _segyrs.File(str(path), scan="full")
    return np.asarray(f.read(np.arange(f.n_traces, dtype=np.int64), 0, f.n_samples))


def _assert_protocol_arrays(payload: dict) -> None:
    for key, val in payload.items():
        if isinstance(val, np.ndarray):
            assert val.flags.c_contiguous, f"{key} is not C-contiguous"
            assert val.dtype.isnative, f"{key} is not native-endian"
            assert not val.flags.writeable, f"{key} is writeable"
            if val.dtype == np.bool_:
                assert np.all(val.view(np.uint8) <= 1), f"{key} has invalid bool bytes"


def _assert_concrete_header_dict(got: dict, expected: dict[str, np.ndarray]) -> None:
    assert set(got) == set(expected)
    for key, ref in expected.items():
        val = got[key]
        assert val is not _fast._LAZY
        assert isinstance(val, np.ndarray)
        assert val.dtype == ref.dtype
        np.testing.assert_array_equal(val, ref)


def test_prop_open_and_validate_refuse_random_directories(tmp_path: Path) -> None:
    """Commit 3693b9f: fix(core): read available RAM and refuse directories on Windows and macOS.

    Passing a directory path to ``segyrs.open`` or ``segyrs.validate`` must always raise
    ``IsADirectoryError`` / ``segyrs.PathIsDirectoryError`` (never ``PermissionError``),
    regardless of ASCII, spaces, or Unicode characters in the directory name.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        directory = tmp_path / _random_dirname(rng, trial)
        directory.mkdir()

        with pytest.raises(segyrs.PathIsDirectoryError) as open_info:
            segyrs.open(directory)
        assert isinstance(open_info.value, IsADirectoryError)
        assert isinstance(open_info.value, segyrs.PathIsDirectoryError)
        assert not isinstance(open_info.value, PermissionError)

        with pytest.raises(segyrs.PathIsDirectoryError) as val_info:
            segyrs.validate(directory)
        assert isinstance(val_info.value, IsADirectoryError)
        assert isinstance(val_info.value, segyrs.PathIsDirectoryError)
        assert not isinstance(val_info.value, PermissionError)

    run_property(check, trials=24, seed=0x5E97_3691)


def test_prop_fractional_budget_works_for_budgeted_ops(tmp_path: Path) -> None:
    """Commit 3693b9f: fix(core): read available RAM and refuse directories on Windows and macOS.

    Fractional RAM budgets in ``(0.05, 0.8]`` rely on platform available-RAM detection and must
    succeed cleanly across ``to_segy``, ``resort``, ``clip``, and ``to_regular``.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        nil = int(rng.integers(2, 5))
        nxl = int(rng.integers(2, 5))
        ns = int(rng.integers(4, 10))
        dt = int(rng.integers(500, 4001))

        il_grid, xl_grid = np.meshgrid(
            _random_axis_labels(rng, nil, allow_decreasing=False),
            _random_axis_labels(rng, nxl, allow_decreasing=False),
            indexing="ij",
        )
        il = il_grid.ravel()
        xl = xl_grid.ravel()
        samples = rng.uniform(-250.0, 250.0, size=(nil * nxl, ns)).astype(np.float32)

        drop_one = trial % 2 == 1 and nil * nxl > 4
        if drop_one:
            drop_idx = int(rng.integers(1, nil * nxl - 1))
            keep = np.delete(np.arange(nil * nxl), drop_idx)
            il_use, xl_use, samples_use = il[keep], xl[keep], samples[keep]
        else:
            il_use, xl_use, samples_use = il, xl, samples

        src = write_segy(
            tmp_path / f"src_{trial}.sgy",
            samples_use,
            fmt=5,
            inline=il_use,
            crossline=xl_use,
            dt=dt,
        )
        vol = segyrs.open(src)
        b_copy, b_resort, b_clip, b_reg = (float(x) for x in rng.uniform(0.0501, 0.8, size=4))

        copy_path = tmp_path / f"copy_{trial}.sgy"
        vol.to_segy(copy_path, budget=b_copy, sync=False)
        np.testing.assert_array_equal(segyrs.open(copy_path).numpy(), vol.numpy())

        resort_path = tmp_path / f"resort_{trial}.sgy"
        report = vol.resort(resort_path, by=("crossline", "inline"), budget=b_resort, sync=False)
        assert report["strategy"] in ("memory", "gather", "external")
        assert segyrs.open(resort_path).attrs["n_traces"] == len(samples_use)

        lo = float(np.float32(rng.uniform(-150.0, -10.0)))
        hi = float(np.float32(rng.uniform(10.0, 150.0)))
        clip_path = tmp_path / f"clip_{trial}.sgy"
        vol.clip(lo, hi, clip_path, budget=b_clip, sync=False)
        np.testing.assert_array_equal(
            _read_file_order_samples(clip_path),
            np.clip(samples_use, np.float32(lo), np.float32(hi)),
        )

        reg_data, reg_mask, _ = vol.to_regular(fill=-999.0, budget=b_reg)
        assert reg_data.shape == (nil, nxl, ns)
        assert int(reg_mask.sum()) == len(samples_use)

        reg_path = tmp_path / f"reg_{trial}.sgy"
        reg_report = vol.to_regular(reg_path, fill=-999.0, budget=b_reg, sync=False)
        assert reg_report == {"cells": nil * nxl, "filled": int(drop_one)}
        assert segyrs.open(reg_path).shape == (nil, nxl, ns)

    run_property(check, trials=16, seed=0x5E97_3692)


def test_prop_protocol_v1_roundtrip_3d_4d_2d(tmp_path: Path) -> None:
    """Commit 8039153: feat: produce and consume seismic_volume and prestack_volume.

    Protocol v1 round-trip ``vol.__minetypes__() -> segyrs.create(...) -> segyrs.open(...)``
    must preserve shape, coordinates, sample interval, and sample values across 3D, 4D, and 2D
    volumes, sample formats, and time-unit conversions (``us``, ``ms``, ``s``).
    """
    formats = ("ieee_float32", "int16", "int32")
    unit_scales = (("us", 1.0), ("ms", 1e-3), ("s", 1e-6))

    def check(rng: np.random.Generator, trial: int) -> None:
        mode = ("3d", "4d", "2d")[trial % 3]
        fmt = formats[int(rng.integers(0, len(formats)))]
        dt = int(rng.integers(250, 8001))
        unit, scale = unit_scales[int(rng.integers(0, len(unit_scales)))]
        src = tmp_path / f"proto_src_{trial}.sgy"
        dst = tmp_path / f"proto_dst_{trial}.sgy"

        if mode == "3d":
            nil = int(rng.integers(2, 5))
            nxl = int(rng.integers(2, 5))
            ns = int(rng.integers(2, 10))
            data = _random_samples(rng, (nil, nxl, ns), fmt)
            il = _random_axis_labels(rng, nil)
            xl = _random_axis_labels(rng, nxl)
            segyrs.create(
                src,
                data,
                sample_format=fmt,
                sample_interval_us=dt,
                inline=il,
                crossline=xl,
                sync=False,
            )
            expect_kind, expect_layout = "seismic_volume", None
        elif mode == "4d":
            nil = int(rng.integers(2, 4))
            nxl = int(rng.integers(2, 4))
            noff = int(rng.integers(2, 4))
            ns = int(rng.integers(2, 8))
            data = _random_samples(rng, (nil, nxl, noff, ns), fmt)
            il = _random_axis_labels(rng, nil)
            xl = _random_axis_labels(rng, nxl)
            off = _random_axis_labels(rng, noff)
            segyrs.create(
                src,
                data,
                sample_format=fmt,
                sample_interval_us=dt,
                inline=il,
                crossline=xl,
                offset=off,
                sync=False,
            )
            expect_kind, expect_layout = "prestack_volume", "grid"
        else:
            n_tr = int(rng.integers(3, 10))
            ns = int(rng.integers(2, 10))
            data = _random_samples(rng, (n_tr, ns), fmt)
            base_il = int(rng.integers(1, 500))
            base_xl = int(rng.integers(1, 500))
            il = rng.integers(base_il, base_il + 6, size=n_tr, dtype=np.int32)
            xl = rng.integers(base_xl, base_xl + 6, size=n_tr, dtype=np.int32)
            off = rng.integers(10, 500, size=n_tr, dtype=np.int32)
            # Guarantee non-uniform fold so the 2D file stays unstructured (trace, time).
            il[0], il[1], il[2] = base_il, base_il, base_il + 10
            xl[0], xl[1], xl[2] = base_xl, base_xl, base_xl + 10
            off[0], off[1] = 100, 200
            segyrs.create(
                src,
                data,
                sample_format=fmt,
                sample_interval_us=dt,
                inline=il,
                crossline=xl,
                offset=off,
                sync=False,
            )
            expect_kind, expect_layout = "prestack_volume", "traces"

        vol = segyrs.open(src)
        payload = vol.__minetypes__()
        _assert_protocol_arrays(payload)
        assert payload["protocol"] == 1
        assert payload["kind"] == expect_kind
        assert payload.get("layout") == expect_layout

        converted_samples = np.ascontiguousarray(payload["samples"] * scale, dtype=np.float64)
        converted_samples.setflags(write=False)
        converted_payload = {
            **payload,
            "sample_unit": unit,
            "samples": converted_samples,
        }

        segyrs.create(dst, converted_payload, sample_format=fmt, sync=False)
        back = segyrs.open(dst)

        assert back.dims == vol.dims
        assert back.shape == vol.shape
        assert back.dtype == vol.dtype
        assert back.attrs["sample_interval_us"] == dt
        np.testing.assert_array_equal(back.coords["time"], vol.coords["time"])
        np.testing.assert_array_equal(back.coords["inline"], vol.coords["inline"])
        np.testing.assert_array_equal(back.coords["crossline"], vol.coords["crossline"])
        if mode in ("4d", "2d"):
            np.testing.assert_array_equal(back.coords["offset"], vol.coords["offset"])
        np.testing.assert_array_equal(back.numpy(), vol.numpy())

    run_property(check, trials=32, seed=0x5E97_8031)


def test_prop_protocol_budget_refuses_oversized_before_allocating() -> None:
    """Commit 8039153: feat: produce and consume seismic_volume and prestack_volume.

    Any positive byte budget strictly smaller than ``vol.nbytes`` must cause
    ``vol.__minetypes__(budget=b)`` to raise ``segyrs.BudgetError`` before decoding any trace.
    """
    small_3d = DATA / "small.sgy"
    small_4d = DATA / "small-ps.sgy"

    def check(rng: np.random.Generator, trial: int) -> None:
        mode = trial % 3
        if mode == 0:
            vol = segyrs.open(small_3d)
            i0 = int(rng.integers(0, 3))
            i1 = int(rng.integers(i0 + 1, 6))
            x0 = int(rng.integers(0, 3))
            x1 = int(rng.integers(x0 + 1, 6))
            t0 = int(rng.integers(0, 20))
            t1 = int(rng.integers(t0 + 2, 51))
            sub = vol.isel(inline=slice(i0, i1), crossline=slice(x0, x1), time=slice(t0, t1))
        elif mode == 1:
            vol = segyrs.open(small_4d)
            nil, nxl, noff, ns = vol.shape
            i0 = int(rng.integers(0, nil))
            i1 = int(rng.integers(i0 + 1, nil + 1))
            x0 = int(rng.integers(0, nxl))
            x1 = int(rng.integers(x0 + 1, nxl + 1))
            t0 = int(rng.integers(0, max(1, ns - 4)))
            t1 = int(rng.integers(t0 + 2, ns + 1))
            if bool(rng.integers(0, 2)):
                sub = vol.isel(
                    inline=slice(i0, i1),
                    crossline=slice(x0, x1),
                    offset=int(rng.integers(0, noff)),
                    time=slice(t0, t1),
                )
            else:
                sub = vol.isel(inline=slice(i0, i1), crossline=slice(x0, x1), time=slice(t0, t1))
        else:
            vol = segyrs.open(small_4d)
            ils = vol.coords["inline"]
            lo = int(ils[int(rng.integers(0, len(ils)))])
            hi = int(ils[-1])
            sub = vol.filter(inline=(min(lo, hi), max(lo, hi)))

        assert sub.nbytes >= 2
        if trial == 0:
            budget = 1
        elif trial == 1:
            budget = sub.nbytes - 1
        else:
            budget = int(rng.integers(1, sub.nbytes))

        assert vol.traces_read == 0
        assert sub.traces_read == 0
        with pytest.raises(segyrs.BudgetError):
            sub.__minetypes__(budget=budget)
        assert vol.traces_read == 0
        assert sub.traces_read == 0

    run_property(check, trials=64, seed=0x5E97_8032)


def test_prop_crossline_major_copy_subset_clip_filter_keep_file_order(tmp_path: Path) -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    On crossline-major 3D files, unselected ``to_segy`` must be byte-for-byte identical, and
    ``sel(...).to_segy(...)``, ``clip(...)``, and ``filter(...)`` must preserve exact file order
    and sample data.
    """
    fmt_choices: tuple[str | None, ...] = (None, "ieee_float32", "ibm_float32")

    def check(rng: np.random.Generator, trial: int) -> None:
        nil = int(rng.integers(3, 6))
        nxl = int(rng.integers(3, 6))
        ns = int(rng.integers(3, 8))
        il_axis = _random_axis_labels(rng, nil, allow_decreasing=False)
        xl_axis = _random_axis_labels(rng, nxl, allow_decreasing=False)

        il_grid, xl_grid = np.meshgrid(il_axis, xl_axis, indexing="xy")
        il = il_grid.ravel()
        xl = xl_grid.ravel()
        # Integer-valued float32 values are exact in both IEEE and IBM float32.
        samples = rng.integers(-500, 501, size=(il.size, ns), dtype=np.int32).astype(np.float32)

        src = write_segy(tmp_path / f"xl_{trial}.sgy", samples, fmt=5, inline=il, crossline=xl)
        vol = segyrs.open(src)
        assert vol.geometry.kind == "crossline_major"

        copy_path = tmp_path / f"xl_copy_{trial}.sgy"
        vol.to_segy(copy_path, sync=False)
        assert copy_path.read_bytes() == src.read_bytes()

        i0 = int(rng.integers(0, nil - 1))
        i1 = int(rng.integers(i0 + 1, nil))
        x0 = int(rng.integers(0, nxl - 1))
        x1 = int(rng.integers(x0 + 1, nxl))
        il_lo, il_hi = int(il_axis[i0]), int(il_axis[i1])
        xl_lo, xl_hi = int(xl_axis[x0]), int(xl_axis[x1])

        keep = np.flatnonzero((il >= il_lo) & (il <= il_hi) & (xl >= xl_lo) & (xl <= xl_hi))
        fmt_choice = fmt_choices[trial % len(fmt_choices)]

        crop_path = tmp_path / f"xl_crop_{trial}.sgy"
        vol.sel(inline=slice(il_lo, il_hi), crossline=slice(xl_lo, xl_hi)).to_segy(
            crop_path, sample_format=fmt_choice, sync=False
        )
        got = segyrs.open(crop_path)
        assert got.geometry.kind == "crossline_major"
        np.testing.assert_array_equal(got.headers["inline"], il[keep])
        np.testing.assert_array_equal(got.headers["crossline"], xl[keep])
        np.testing.assert_array_equal(_read_file_order_samples(crop_path), samples[keep])

        clip_path = tmp_path / f"xl_clip_{trial}.sgy"
        if trial % 2 == 0:
            vol.clip(-1e6, 1e6, clip_path, sync=False)
            assert clip_path.read_bytes() == src.read_bytes()
        else:
            lo = float(rng.integers(-300, -10))
            hi = float(rng.integers(10, 300))
            vol.clip(lo, hi, clip_path, sync=False)
            got_clip = segyrs.open(clip_path)
            assert got_clip.geometry.kind == "crossline_major"
            np.testing.assert_array_equal(got_clip.headers["inline"], il)
            np.testing.assert_array_equal(got_clip.headers["crossline"], xl)
            np.testing.assert_array_equal(
                _read_file_order_samples(clip_path),
                np.clip(samples, lo, hi).astype(np.float32),
            )

        kept = vol.filter(inline=(il_lo, il_hi), crossline=(xl_lo, xl_hi))
        np.testing.assert_array_equal(kept.coords["trace"], keep)
        np.testing.assert_array_equal(kept.numpy(), samples[keep])

    run_property(check, trials=24, seed=0x5E97_BC01)


def test_prop_create_refuses_zero_sample_interval_no_file(tmp_path: Path) -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    ``segyrs.create(..., sample_interval_us=0)`` must raise ``segyrs.SpecError`` and leave no
    file behind across arbitrary array shapes and numeric dtypes / formats.
    """
    specs = (
        (np.float32, "ieee_float32"),
        (np.float32, "ibm_float32"),
        (np.float64, "ieee_float64"),
        (np.int16, "int16"),
        (np.int32, "int32"),
    )

    def check(rng: np.random.Generator, trial: int) -> None:
        ndim = (2, 3, 4)[trial % 3]
        lead = tuple(int(rng.integers(1, 5)) for _ in range(ndim - 1))
        shape = (*lead, int(rng.integers(1, 9)))
        dtype, fmt = specs[int(rng.integers(0, len(specs)))]
        data = np.zeros(shape, dtype=dtype)
        dest = tmp_path / f"zero_dt_{trial}.sgy"

        with pytest.raises(segyrs.SpecError):
            segyrs.create(dest, data, sample_format=fmt, sample_interval_us=0, sync=False)
        assert not dest.exists()

    run_property(check, trials=24, seed=0x5E97_BC02)


def test_prop_non_segy_blobs_refused_with_segyrs_error(tmp_path: Path) -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    Random short text files and random binary noise blobs must be refused by ``segyrs.open``
    with ``segyrs.TruncatedError``, ``segyrs.NotSegyError``, or ``segyrs.SegyrsError``.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        blob = tmp_path / f"blob_{trial}.bin"
        kind = trial % 3
        if kind == 0:
            text = _random_text(rng, min_len=0, max_len=200)
            blob.write_text(text, encoding="utf-8")
            with pytest.raises((segyrs.TruncatedError, segyrs.NotSegyError)):
                segyrs.open(blob)
        elif kind == 1:
            size = int(rng.integers(0, 3600))
            raw = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
            blob.write_bytes(raw)
            with pytest.raises((segyrs.TruncatedError, segyrs.NotSegyError)):
                segyrs.open(blob)
        else:
            size = int(rng.integers(3600, 9000))
            raw = bytearray(rng.integers(0, 256, size=size, dtype=np.uint8).tobytes())
            if bool(rng.integers(0, 2)):
                magic = _NON_SEGY_MAGICS[int(rng.integers(0, len(_NON_SEGY_MAGICS)))]
                raw[: len(magic)] = magic
            blob.write_bytes(bytes(raw))
            with pytest.raises((segyrs.TruncatedError, segyrs.NotSegyError, segyrs.SegyrsError)):
                segyrs.open(blob)

    run_property(check, trials=48, seed=0x5E97_BC03)


def test_prop_all_errors_pickle_roundtrip_with_random_payloads() -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    Every exception class exported in ``segyrs.__all__`` must survive ``pickle.dumps`` /
    ``pickle.loads`` with random ASCII/Unicode messages, preserving exact class, ``args``,
    and ``.problems`` on ``ValidationError``.
    """
    assert _ERROR_CLASSES
    assert segyrs.ValidationError in _ERROR_CLASSES

    def check(rng: np.random.Generator, trial: int) -> None:
        cls = _ERROR_CLASSES[trial % len(_ERROR_CLASSES)]
        protocol = int(rng.integers(0, pickle.HIGHEST_PROTOCOL + 1))
        msg = _random_text(rng, min_len=1, max_len=60)

        if issubclass(cls, OSError) and bool(rng.integers(0, 2)):
            errno = int(rng.integers(1, 130))
            fname = _random_dirname(rng, trial) + ".sgy"
            err = cls(errno, msg, fname)
        else:
            err = cls(msg)

        if cls is segyrs.ValidationError:
            n_probs = int(rng.integers(0, 7))
            err.problems = [_random_text(rng, min_len=1, max_len=40) for _ in range(n_probs)]

        back = pickle.loads(pickle.dumps(err, protocol=protocol))
        assert type(back) is cls
        assert back.args == err.args
        assert str(back) == str(err)
        if issubclass(cls, OSError):
            assert back.errno == err.errno
            assert back.filename == err.filename
        if cls is segyrs.ValidationError:
            assert back.problems == err.problems

        # Also exercise ValidationError with randomized problem lists frequently.
        val_err = segyrs.ValidationError(_random_text(rng, min_len=1, max_len=40))
        val_err.problems = [
            _random_text(rng, min_len=1, max_len=40) for _ in range(int(rng.integers(1, 6)))
        ]
        val_back = pickle.loads(pickle.dumps(val_err, protocol=protocol))
        assert type(val_back) is segyrs.ValidationError
        assert val_back.args == val_err.args
        assert val_back.problems == val_err.problems

    run_property(check, trials=64, seed=0x5E97_BC04)


def test_prop_lazy_headers_never_leak_sentinel_under_dict_ops() -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    ``LazyHeaders`` must never leak its internal ``_LAZY`` sentinel under any dict conversion
    or mapping operation (``dict(h)``, ``{**h}``, ``==``, ``!=``, ``copy``, ``items``,
    ``values``), and every value must be a concrete ``np.ndarray`` matching full eager headers.
    """
    fixtures = (DATA / "small.sgy", DATA / "small-ps.sgy")
    eager_by_path: dict[Path, dict[str, np.ndarray]] = {}
    for path in fixtures:
        f = _segyrs.File(str(path), scan="full")
        eager_by_path[path] = f.header_columns(f.standard_fields())

    def check(rng: np.random.Generator, trial: int) -> None:
        path = fixtures[trial % len(fixtures)]
        full_eager = eager_by_path[path]
        all_keys = list(full_eager)

        vol = segyrs.open(path)
        if trial % 2 == 0:
            target = vol
            expected = full_eager
        else:
            il_sel = rng.choice(
                vol.sizes["inline"],
                size=int(rng.integers(1, vol.sizes["inline"] + 1)),
                replace=False,
            )
            xl_sel = rng.choice(
                vol.sizes["crossline"],
                size=int(rng.integers(1, vol.sizes["crossline"] + 1)),
                replace=False,
            )
            target = vol.isel(inline=il_sel, crossline=xl_sel)
            flat = target._traces.reshape(-1)
            expected = {k: v[flat] for k, v in full_eager.items()}

        def fresh_headers() -> dict[str, np.ndarray]:
            h = target.headers
            n_pre = int(rng.integers(0, min(8, len(all_keys))))
            for key in rng.choice(all_keys, size=n_pre, replace=False):
                arr = h[str(key)]
                assert arr is not _fast._LAZY
                assert isinstance(arr, np.ndarray)
            return h

        ops = (
            lambda: _assert_concrete_header_dict(dict(fresh_headers()), expected),
            lambda: _assert_concrete_header_dict({**fresh_headers()}, expected),
            lambda: _assert_concrete_header_dict(fresh_headers().copy(), expected),
            lambda: _assert_concrete_header_dict(dict(fresh_headers().items()), expected),
        )
        # Rotate which conversion hits the cold HeaderCache first across trials.
        rot = trial % len(ops)
        for op in ops[rot:] + ops[:rot]:
            op()

        h_vals = fresh_headers()
        vals = list(h_vals.values())
        assert len(vals) == len(expected)
        for key, val in zip(h_vals.keys(), vals, strict=True):
            assert val is not _fast._LAZY
            assert isinstance(val, np.ndarray)
            np.testing.assert_array_equal(val, expected[key])

        h_eq = fresh_headers()
        d_eq = dict(h_eq)
        assert h_eq == d_eq
        assert d_eq == h_eq
        assert (h_eq != d_eq) is False

        # Compare still-lazy LazyHeaders against dicts sharing the same HeaderCache.
        ref_shared = dict(vol.headers)
        h_lazy_eq = vol.headers
        assert h_lazy_eq == ref_shared
        assert ref_shared == h_lazy_eq
        assert (h_lazy_eq != ref_shared) is False

        other: dict[str, object] = dict(ref_shared)
        if trial % 3 == 0:
            drop_key = str(rng.choice(all_keys))
            del other[drop_key]
        elif trial % 3 == 1:
            other["__extra_key__"] = np.zeros(1, dtype=np.int32)
        else:
            drop_key = str(rng.choice(all_keys))
            other["__renamed_key__"] = other.pop(drop_key)
        h_ne = vol.headers
        assert h_ne != other
        assert other != h_ne
        assert (h_ne == other) is False

    run_property(check, trials=32, seed=0x5E97_BC05)


def test_prop_label_selection_matches_trace_headers(tmp_path: Path) -> None:
    """Commit bc78304: squashed 0.1.0 release-audit & ledger bug fixes.

    Randomized ``sel(...)`` and ``isel(...)`` slices on 3D and 4D grids with increasing or
    decreasing axes and arbitrary starts/steps must match the exact underlying trace headers
    and decoded sample values.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        is_4d = trial % 2 == 1
        nil = int(rng.integers(3, 6))
        nxl = int(rng.integers(3, 6))
        ns = int(rng.integers(4, 9))
        dt = int(rng.integers(1000, 5001))

        il_axis = _random_axis_labels(rng, nil, allow_decreasing=True)
        xl_axis = _random_axis_labels(rng, nxl, allow_decreasing=True)

        if is_4d:
            noff = int(rng.integers(2, 5))
            off_axis = _random_axis_labels(rng, noff, allow_decreasing=True)
            il_g, xl_g, off_g = np.meshgrid(il_axis, xl_axis, off_axis, indexing="ij")
            il_flat, xl_flat, off_flat = il_g.ravel(), xl_g.ravel(), off_g.ravel()
            n_tr = il_flat.size
            samples = rng.uniform(-500.0, 500.0, size=(n_tr, ns)).astype(np.float32)
            src = write_segy(
                tmp_path / f"sel4d_{trial}.sgy",
                samples,
                fmt=5,
                inline=il_flat,
                crossline=xl_flat,
                offset=off_flat,
                dt=dt,
            )
            oracle = {
                (int(a), int(b), int(c)): samples[idx]
                for idx, (a, b, c) in enumerate(zip(il_flat, xl_flat, off_flat, strict=True))
            }
        else:
            indexing = "xy" if bool(rng.integers(0, 2)) else "ij"
            il_g, xl_g = np.meshgrid(il_axis, xl_axis, indexing=indexing)
            il_flat, xl_flat = il_g.ravel(), xl_g.ravel()
            n_tr = il_flat.size
            samples = rng.uniform(-500.0, 500.0, size=(n_tr, ns)).astype(np.float32)
            src = write_segy(
                tmp_path / f"sel3d_{trial}.sgy",
                samples,
                fmt=5,
                inline=il_flat,
                crossline=xl_flat,
                dt=dt,
            )
            oracle = {
                (int(a), int(b)): samples[idx]
                for idx, (a, b) in enumerate(zip(il_flat, xl_flat, strict=True))
            }

        vol = segyrs.open(src)
        times = vol.coords["time"]

        def rand_label_slice(axis: np.ndarray) -> slice:
            n = len(axis)
            i0 = int(rng.integers(0, n))
            i1 = int(rng.integers(i0, n))
            start = None if rng.random() < 0.2 else int(axis[i0])
            stop = None if rng.random() < 0.2 else int(axis[i1])
            step = int(rng.choice([1, 2])) if rng.random() < 0.4 else None
            return slice(start, stop, step)

        def rand_pos_slice(n: int, *, allow_negative: bool = True) -> slice:
            if allow_negative and rng.random() < 0.35:
                i1 = int(rng.integers(0, n))
                i0 = int(rng.integers(i1, n))
                step = -int(rng.choice([1, 2]))
                return slice(i0, None if i1 == 0 else i1 - 1, step)
            i0 = int(rng.integers(0, n))
            i1 = int(rng.integers(i0 + 1, n + 1))
            step = int(rng.choice([1, 2]))
            return slice(i0, i1, step)

        def verify_sub(sub: segyrs.Volume) -> None:
            arr = sub.numpy()
            sub_t_idx = np.array([int(np.flatnonzero(times == t)[0]) for t in sub.coords["time"]])
            sub_il = sub.coords["inline"]
            sub_xl = sub.coords["crossline"]
            h = sub.headers
            if is_4d:
                sub_off = sub.coords["offset"]
                assert arr.shape == (len(sub_il), len(sub_xl), len(sub_off), len(sub_t_idx))
                exp_il, exp_xl, exp_off = np.meshgrid(sub_il, sub_xl, sub_off, indexing="ij")
                np.testing.assert_array_equal(h["inline"], exp_il.ravel())
                np.testing.assert_array_equal(h["crossline"], exp_xl.ravel())
                np.testing.assert_array_equal(h["offset"], exp_off.ravel())
                for i, a in enumerate(sub_il):
                    for j, b in enumerate(sub_xl):
                        for k, c in enumerate(sub_off):
                            np.testing.assert_array_equal(
                                arr[i, j, k],
                                oracle[(int(a), int(b), int(c))][sub_t_idx],
                            )
            else:
                assert arr.shape == (len(sub_il), len(sub_xl), len(sub_t_idx))
                exp_il, exp_xl = np.meshgrid(sub_il, sub_xl, indexing="ij")
                np.testing.assert_array_equal(h["inline"], exp_il.ravel())
                np.testing.assert_array_equal(h["crossline"], exp_xl.ravel())
                for i, a in enumerate(sub_il):
                    for j, b in enumerate(sub_xl):
                        np.testing.assert_array_equal(
                            arr[i, j],
                            oracle[(int(a), int(b))][sub_t_idx],
                        )

        sel_kwargs = {
            "inline": rand_label_slice(vol.coords["inline"]),
            "crossline": rand_label_slice(vol.coords["crossline"]),
            "time": rand_label_slice(times),
        }
        isel_kwargs = {
            "inline": rand_pos_slice(vol.sizes["inline"]),
            "crossline": rand_pos_slice(vol.sizes["crossline"]),
            "time": rand_pos_slice(vol.sizes["time"], allow_negative=False),
        }
        if is_4d:
            sel_kwargs["offset"] = rand_label_slice(vol.coords["offset"])
            isel_kwargs["offset"] = rand_pos_slice(vol.sizes["offset"])

        verify_sub(vol.sel(**sel_kwargs))
        verify_sub(vol.isel(**isel_kwargs))

    run_property(check, trials=32, seed=0x5E97_BC06)
