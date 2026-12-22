"""Protocol version 1 for ``seismic_volume`` and ``prestack_volume``.

``Volume.__minetypes__`` builds the dict. ``segyrs.create`` reads one. Neither
path imports another library. The sample axis stays in the producer's unit on
the way out (``"us"``). On the way in, a time axis in ``"us"``, ``"ms"`` or
``"s"`` becomes the integer microsecond interval SEG-Y stores.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from . import _segyrs

_DATA = {np.dtype(k) for k in ("float32", "float64", "int8", "int16", "int32")}
_TIME_TO_US = {"us": 1.0, "ms": 1_000.0, "s": 1_000_000.0}
_SCALARS = (1, -1, -10, -100, -1000, -10000, 10, 100, 1000, 10000)
_I32 = 2**31 - 1
_COORD_TRIPLETS = (
    ("source_coords", ("source_x", "source_y", "source_elev")),
    ("receiver_coords", ("group_x", "group_y", "group_elev")),
)


class Prepared(NamedTuple):
    data: np.ndarray
    interval_us: int
    inline: Any
    crossline: Any
    offset: Any
    headers: dict[str, Any]
    length_unit: str | None


def prepare(obj: Any, interval_us: int | float | None) -> Prepared | None:
    """Decode a protocol object or mapping for ``segyrs.create``, or return ``None``."""
    if isinstance(obj, np.ndarray):
        return None
    method = getattr(obj, "__minetypes__", None)
    if callable(method):
        spec = method()
        if not isinstance(spec, dict):
            raise _segyrs.SegyrsValueError("__minetypes__ must return a dict")
    elif isinstance(obj, Mapping):
        spec = dict(obj)
    else:
        return None
    return _consume(spec, interval_us)


def produce(vol: Any, budget: int | float | None) -> dict:
    """Dict for ``vol``. Checks ``budget`` before decoding samples."""
    if vol._src.vertical == "depth":
        raise _segyrs.SegyrsValueError(
            "vertical_domain: depth volumes cannot be exported as time in microseconds"
        )
    kind, layout = _kind(vol)
    _check_data_meta(vol.shape, vol.dtype)
    samples = _readonly(vol._src.axis()[vol._vsel_index()], np.float64)
    _finite(samples, "samples")
    _monotonic(samples, "samples", increasing=True)
    _segyrs.check_budget(vol.nbytes, budget)
    data = _readonly(vol.numpy())
    mask = _readonly(_indexed(vol._src.trace_mask(), vol._traces), np.bool_)
    _no_live_inf(data, mask)
    out: dict[str, Any] = {
        "protocol": 1,
        "kind": kind,
        "columns": {},
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": {"meters": "m", "feet": "ft"}.get(vol.attrs.get("measurement_system")),
        "data": data,
        "samples": samples,
        "trace_mask": mask,
        "affine": None,
        "vertical_domain": "time",
        "sample_unit": "us",
        "attrs": {},
    }
    if layout is not None:
        out["layout"] = layout
    if layout == "traces":
        out["inlines"] = _per_trace(vol, "inline")
        out["crosslines"] = _per_trace(vol, "crossline")
        out["offsets"] = _per_trace(vol, "offset", np.float64)
        for key, names in _COORD_TRIPLETS:
            arr = _xyz(vol, *names)
            _live_finite(arr, mask, key)
            out[key] = arr
    else:
        for key, name in (("inlines", "inline"), ("crosslines", "crossline")):
            out[key] = _readonly(vol._labels[name], np.int64)
            _monotonic(out[key], key, increasing=False)
        if layout == "grid":
            out["offsets"] = _readonly(vol._labels["offset"], np.float64)
            _finite(out["offsets"], "offsets")
            _monotonic(out["offsets"], "offsets", increasing=False)
            out["source_coords"] = None
            out["receiver_coords"] = None
    cdp_mask = _cdp_mask(mask, layout)
    for key, arr in zip(("cdp_x", "cdp_y"), _cdp(vol, layout), strict=True):
        _live_finite(arr, cdp_mask, key)
        out[key] = arr
    return out


def _consume(spec: dict, interval_us: int | float | None) -> Prepared:
    protocol = _key(spec, "protocol")
    if isinstance(protocol, bool) or protocol != 1:
        raise _segyrs.SegyrsValueError(f"protocol: segyrs accepts protocol 1, not {protocol!r}")
    kind = _key(spec, "kind")
    if kind not in ("seismic_volume", "prestack_volume"):
        raise _segyrs.SegyrsValueError(
            f"kind: segyrs.create accepts seismic_volume or prestack_volume, not {kind!r}"
        )
    for name in ("columns", "units", "categories"):
        value = _key(spec, name)
        if not isinstance(value, dict) or value:
            raise _segyrs.SegyrsValueError(f"{name}: a {kind} carries an empty dict")
    _nonempty_str(_key(spec, "crs"), "crs: an empty string is not a CRS; pass None")
    length_unit = _nonempty_str(
        _key(spec, "length_unit"), "length_unit: an empty unit is not allowed; pass None"
    )
    attrs = _key(spec, "attrs")
    if not isinstance(attrs, dict) or not _json_ok(attrs):
        raise _segyrs.SegyrsValueError("attrs: expected a JSON object with no NaN and no Inf")
    unit = _key(spec, "sample_unit")
    _domain(_key(spec, "vertical_domain"), unit)
    layout = None
    if kind == "prestack_volume":
        layout = _key(spec, "layout")
        if layout not in ("grid", "traces"):
            raise _segyrs.SegyrsValueError(f"layout: {layout!r} is not 'grid' or 'traces'")
    data = _array(spec, "data", None, None)
    _check_data_meta(data.shape, data.dtype)
    if data.ndim != (4 if layout == "grid" else 3 if layout is None else 2):
        raise _segyrs.SegyrsValueError(
            f"data: shape {data.shape} is not the {kind} {layout or 'post-stack'} shape"
        )
    samples = _array(spec, "samples", np.float64, (data.shape[-1],))
    _finite(samples, "samples")
    _monotonic(samples, "samples", increasing=True)
    interval, t0 = _interval(samples, unit, interval_us)
    mask = _array(spec, "trace_mask", np.bool_, data.shape[:-1])
    offsets = None
    if layout == "traces":
        n_tr = (data.shape[0],)
        inlines = _optional_array(spec, "inlines", np.int64, n_tr)
        crosslines = _optional_array(spec, "crosslines", np.int64, n_tr)
        offsets = _optional_array(spec, "offsets", np.float64, n_tr)
        if offsets is not None:
            offsets = _whole_numbers(offsets, "offsets")
    else:
        inlines = _array(spec, "inlines", np.int64, (data.shape[0],))
        crosslines = _array(spec, "crosslines", np.int64, (data.shape[1],))
        _monotonic(inlines, "inlines", increasing=False)
        _monotonic(crosslines, "crosslines", increasing=False)
        if layout == "grid":
            offsets = _array(spec, "offsets", np.float64, (data.shape[2],))
            _finite(offsets, "offsets")
            _monotonic(offsets, "offsets", increasing=False)
            offsets = _whole_numbers(offsets, "offsets")
    for name, arr in (("inlines", inlines), ("crosslines", crosslines)):
        if arr is not None:
            _fits_i32(arr, name)
    _no_live_inf(data, mask)
    headers = _headers(spec, data.shape, layout, mask, t0)
    return Prepared(data, interval, inlines, crosslines, offsets, headers, length_unit)


def _check_data_meta(shape: tuple[int, ...], dtype: np.dtype) -> None:
    if dtype not in _DATA:
        raise _segyrs.SegyrsValueError(
            f"data: dtype {dtype} is not float32, float64, int8, int16 or int32"
        )
    if any(size < 1 for size in shape):
        raise _segyrs.SegyrsValueError(f"data: each axis length must be >= 1, not {shape}")


def _kind(vol: Any) -> tuple[str, str | None]:
    if isinstance(vol._vsel, int):
        raise _segyrs.SegyrsValueError(
            f"data: __minetypes__ needs a sample axis; this selection has dims {vol.dims}"
        )
    kinds = {
        ("inline", "crossline"): ("seismic_volume", None),
        ("inline", "crossline", "offset"): ("prestack_volume", "grid"),
        ("trace",): ("prestack_volume", "traces"),
    }
    found = kinds.get(vol._tdims)
    if found is None:
        raise _segyrs.SegyrsValueError(
            f"kind: dims {vol.dims} are not a seismic_volume or a prestack_volume"
        )
    return found


def _headers(spec: dict, shape: tuple[int, ...], layout: str | None, mask: np.ndarray, t0: int):
    headers: dict[str, Any] = {"trace_id": np.where(mask, 1, 2).astype(np.int64, copy=False)}
    if t0:
        stored, scalar = _fit_i16(t0 / 1000.0, t0)
        headers["delay"] = np.full(int(np.prod(shape[:-1])), stored, dtype=np.int64)
        headers["time_scalar"] = scalar
    cdp_x, cdp_y = _consume_cdp(spec, shape, layout)
    named: list[tuple[str, np.ndarray | None]] = [("cdp_x", cdp_x), ("cdp_y", cdp_y)]
    if layout == "traces":
        for key, (xn, yn, zn) in _COORD_TRIPLETS:
            arr = _optional_array(spec, key, np.float64, (shape[0], 3))
            if arr is not None:
                arr = _clean_dead(arr, mask, key)
                named += [(xn, arr[:, 0]), (yn, arr[:, 1])]
                headers[zn] = arr[:, 2]
    elif layout == "grid":
        for name in ("source_coords", "receiver_coords"):
            if _key(spec, name) is not None:
                raise _segyrs.SegyrsValueError(f"{name}: a pre-stack grid carries {name} as None")
    horiz = [(name, values) for name, values in named if values is not None]
    if horiz:
        headers["scalco"] = _scalar_for(horiz)
        headers.update(horiz)
    elev = [(n, headers[n]) for n in ("source_elev", "group_elev") if n in headers]
    if elev:
        headers["scalel"] = _scalar_for(elev)
    return headers


def _consume_cdp(spec: dict, shape: tuple[int, ...], layout: str | None):
    affine = _affine(_key(spec, "affine"))
    x, y = _key(spec, "cdp_x"), _key(spec, "cdp_y")
    if (x is None) ^ (y is None):
        raise _segyrs.SegyrsValueError("cdp_x and cdp_y: set both, or set neither")
    if affine is not None and x is not None:
        raise _segyrs.SegyrsValueError("affine: set this or the CDP pair, not both")
    if affine is None and x is None:
        return None, None
    bin_shape = shape[:1] if layout == "traces" else shape[:2]
    if affine is not None:
        if layout == "traces":
            raise _segyrs.SegyrsValueError("affine: a traces layout has affine None")
        x0, ax_il, ax_xl, y0, ay_il, ay_xl = affine
        ii = np.arange(shape[0], dtype=np.float64)[:, None]
        jj = np.arange(shape[1], dtype=np.float64)[None, :]
        x, y = x0 + ii * ax_il + jj * ax_xl, y0 + ii * ay_il + jj * ay_xl
    else:
        live = _cdp_mask(spec["trace_mask"], layout)
        x = _clean_dead(_array_value(x, "cdp_x", np.float64, bin_shape), live, "cdp_x")
        y = _clean_dead(_array_value(y, "cdp_y", np.float64, bin_shape), live, "cdp_y")
    if layout == "grid":
        x = np.broadcast_to(x[:, :, None], shape[:3])
        y = np.broadcast_to(y[:, :, None], shape[:3])
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def _interval(samples: np.ndarray, unit: str, given: int | float | None) -> tuple[int, int]:
    if samples.size == 1 and given is None:
        raise _segyrs.SegyrsValueError(
            "sample_interval_us: one sample does not determine the interval"
        )
    us = samples * _TIME_TO_US[unit]
    nearest = np.rint(us)
    if float(np.max(np.abs(us - nearest))) > 1e-3:
        raise _segyrs.SegyrsValueError("samples: values are not whole numbers of microseconds")
    ticks = nearest.astype(np.int64)
    if ticks.size == 1:
        return _whole_us(given), int(ticks[0])
    diffs = np.diff(ticks)
    if not np.all(diffs == diffs[0]) or int(diffs[0]) <= 0:
        raise _segyrs.SegyrsValueError("samples: the axis is not a uniform step in time")
    step = int(diffs[0])
    if given is not None and _whole_us(given) != step:
        raise _segyrs.SegyrsValueError(
            f"sample_interval_us: {given} does not match the sample axis step of {step} us"
        )
    return step, int(ticks[0])


def _whole_us(interval: int | float) -> int:
    if (
        isinstance(interval, (bool, np.bool_))
        or not isinstance(interval, (int, float, np.integer, np.floating))
        or (isinstance(interval, (float, np.floating)) and not np.isfinite(interval))
        or int(interval) != interval
        or int(interval) <= 0
    ):
        raise _segyrs.SegyrsValueError(
            f"sample_interval_us: {interval!r} is not a positive whole number of microseconds"
        )
    return int(interval)


def _domain(domain: Any, unit: Any) -> None:
    if domain not in ("time", "depth"):
        raise _segyrs.SegyrsValueError(f"vertical_domain: {domain!r} is not 'time' or 'depth'")
    if domain == "time" and unit not in _TIME_TO_US:
        raise _segyrs.SegyrsValueError(f"sample_unit: {unit!r} is not 'us', 'ms' or 's'")
    if domain == "depth":
        if unit not in ("m", "ft"):
            raise _segyrs.SegyrsValueError(f"sample_unit: {unit!r} is not 'm' or 'ft'")
        raise _segyrs.SegyrsValueError(
            "sample_unit: segyrs stores the sample interval as integer microseconds"
            f" and does not relabel {unit!r} as time"
        )


def _cdp(vol: Any, layout: str | None) -> tuple[np.ndarray, np.ndarray]:
    pair = []
    for key in ("cdp_x", "cdp_y"):
        vals = _indexed(vol._src.trace_coord(key), vol._traces)
        if layout == "grid":
            vals = _bin_coord(vals, key)
        pair.append(_readonly(vals, np.float64))
    return pair[0], pair[1]


def _bin_coord(values: np.ndarray, key: str) -> np.ndarray:
    first = values[:, :, 0]
    if values.shape[-1] == 1:
        return first
    rest, base = values[:, :, 1:], first[:, :, None]
    if not np.all((rest == base) | (np.isnan(rest) & np.isnan(base))):
        raise _segyrs.SegyrsValueError(f"{key}: a pre-stack grid bin has more than one {key}")
    return first


def _cdp_mask(mask: np.ndarray, layout: str | None) -> np.ndarray:
    return np.any(mask, axis=-1) if layout == "grid" else mask


def _per_trace(vol: Any, name: str, dtype: Any = np.int64) -> np.ndarray | None:
    col = vol._src.trace_coord(name)
    if col is None:
        return None
    return _readonly(_indexed(col, vol._traces).reshape(-1), dtype)


def _xyz(vol: Any, xname: str, yname: str, zname: str) -> np.ndarray:
    cols = [
        _readonly(_indexed(vol._src.trace_coord(n), vol._traces).reshape(-1), np.float64)
        for n in (xname, yname, zname)
    ]
    return _readonly(np.column_stack(cols))


def _indexed(full: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Values of ``full`` at ``index``. A contiguous increasing run is a view."""
    index = np.asarray(index)
    flat = np.ascontiguousarray(index).reshape(-1)
    if flat.size == 0:
        out = np.empty(index.shape, dtype=full.dtype)
    elif flat.size == 1 or np.all(flat[1:] - flat[:-1] == 1):
        start, stop = int(flat[0]), int(flat[-1]) + 1
        out = (
            full[start:stop].reshape(index.shape)
            if 0 <= start <= stop <= len(full)
            else full[index]
        )
    else:
        out = full[index]
    return _readonly(out)


def _readonly(values: Any, dtype: Any = None) -> np.ndarray:
    arr = np.asarray(values)
    want = arr.dtype if dtype is None else np.dtype(dtype)
    if arr.dtype == want and arr.flags.c_contiguous and _native(arr):
        if arr.flags.writeable:
            arr = arr.view()
            arr.setflags(write=False)
        return arr
    out = np.ascontiguousarray(arr, dtype=want)
    out.setflags(write=False)
    return out


def _native(arr: np.ndarray) -> bool:
    return arr.dtype.byteorder in ("=", "|", "<" if sys.byteorder == "little" else ">")


def _key(spec: dict, key: str) -> Any:
    if key not in spec:
        raise _segyrs.SegyrsValueError(f"{key}: missing")
    return spec[key]


def _array(spec: dict, key: str, dtype: Any, shape: Any) -> np.ndarray:
    return _array_value(_key(spec, key), key, dtype, shape)


def _optional_array(spec: dict, key: str, dtype: Any, shape: Any) -> np.ndarray | None:
    value = _key(spec, key)
    return None if value is None else _array_value(value, key, dtype, shape)


def _array_value(value: Any, key: str, dtype: Any, shape: Any) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise _segyrs.SegyrsValueError(f"{key}: expected a numpy array")
    if dtype is not None:
        want = np.dtype(dtype)
        if value.dtype != want:
            raise _segyrs.SegyrsValueError(f"{key}: dtype {value.dtype} is not {want.name}")
        if shape is not None and value.shape != shape:
            raise _segyrs.SegyrsValueError(f"{key}: shape {value.shape} is not {shape}")
    if not value.flags.c_contiguous:
        raise _segyrs.SegyrsValueError(f"{key}: the array is not C-contiguous")
    if not _native(value):
        raise _segyrs.SegyrsValueError(f"{key}: the array is not native-endian")
    if dtype is not None and want == np.bool_ and not np.all(value.view(np.uint8) <= 1):
        raise _segyrs.SegyrsValueError(f"{key}: bool bytes must be 0x00 or 0x01")
    return value


def _affine(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    err = "affine: expected 6 finite floats, or None"
    try:
        if isinstance(value, str | bytes | Mapping):
            raise TypeError
        seq = list(value)
        if len(seq) != 6 or any(isinstance(v, bool | np.bool_) for v in seq):
            raise TypeError
        arr = np.asarray(seq, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise _segyrs.SegyrsValueError(err) from exc
    if arr.shape != (6,) or not np.all(np.isfinite(arr)):
        raise _segyrs.SegyrsValueError(err)
    return tuple(float(v) for v in arr)


def _nonempty_str(value: Any, msg: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _segyrs.SegyrsValueError(msg)
    return value.strip()


def _json_ok(value: Any) -> bool:
    if value is None or isinstance(value, str | int):
        return True
    if isinstance(value, float):
        return bool(np.isfinite(value))
    if isinstance(value, list | tuple):
        return all(_json_ok(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_ok(v) for k, v in value.items())
    return False


def _finite(values: np.ndarray, key: str) -> None:
    if not np.all(np.isfinite(values)):
        raise _segyrs.SegyrsValueError(f"{key}: values must be finite")


def _monotonic(values: np.ndarray, key: str, *, increasing: bool) -> None:
    if values.size < 2:
        return
    up = bool(np.all(values[1:] > values[:-1]))
    ok = up if increasing else (up or bool(np.all(values[1:] < values[:-1])))
    if not ok:
        word = "strictly increasing" if increasing else "strictly monotonic"
        raise _segyrs.SegyrsValueError(f"{key}: values are not {word}")


def _fits_i32(values: np.ndarray, key: str) -> None:
    if np.any((values < -_I32 - 1) | (values > _I32)):
        raise _segyrs.SegyrsValueError(f"{key}: a value does not fit an int32 header")


def _whole_numbers(values: np.ndarray, key: str) -> np.ndarray:
    _finite(values, key)
    nearest = np.rint(values)
    if float(np.max(np.abs(values - nearest))) > 1e-6:
        raise _segyrs.SegyrsValueError(
            f"{key}: {key} is not a whole number, and the SEG-Y offset word is an int32"
        )
    _fits_i32(nearest, key)
    return np.ascontiguousarray(nearest, dtype=np.int64)


def _live_finite(values: np.ndarray, mask: np.ndarray, key: str) -> np.ndarray:
    bad = ~np.isfinite(values)
    bad_trace = bad.any(axis=-1) if values.ndim == mask.ndim + 1 else bad
    if np.any(bad_trace & mask):
        raise _segyrs.SegyrsValueError(f"{key}: a live trace is not finite")
    return bad


def _clean_dead(values: np.ndarray, mask: np.ndarray, key: str) -> np.ndarray:
    bad = _live_finite(values, mask, key)
    if not np.any(bad):
        return values
    out = np.array(values, copy=True)
    out[bad] = 0.0
    return out


def _no_live_inf(data: np.ndarray, mask: np.ndarray) -> None:
    if data.dtype.kind != "f":
        return
    rows = np.reshape(data, (-1, data.shape[-1]))
    live = np.reshape(mask, (-1,))
    for start in range(0, live.size, 4096):
        chosen = live[start : start + 4096]
        if chosen.all():
            if np.isinf(rows[start : start + 4096]).any():
                raise _segyrs.SegyrsValueError("data: a live trace contains infinity")
        elif chosen.any() and np.isinf(rows[start : start + 4096][chosen]).any():
            raise _segyrs.SegyrsValueError("data: a live trace contains infinity")


def _fit_i16(delay_ms: float, t0_us: int) -> tuple[int, int]:
    for scalar in _SCALARS:
        raw = delay_ms * (-scalar) if scalar < 0 else delay_ms / scalar
        whole = round(raw)
        if -32768 <= whole <= 32767:
            scaled = whole * scalar if scalar > 0 else whole / (-scalar)
            if abs(scaled * 1000.0 - t0_us) < 1e-4:
                return whole, scalar
    raise _segyrs.SegyrsValueError(f"samples: start {t0_us} us does not fit the delay header")


def _scalar_for(named: list[tuple[str, np.ndarray]]) -> int:
    flats = []
    for _, values in named:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(flat)):
            names = ", ".join(name for name, _ in named)
            raise _segyrs.SegyrsValueError(f"{named[0][0]}: {names} do not fit one SEG-Y scalar")
        flats.append(flat)
    for scalar in _SCALARS:
        if all(_exact_raw(flat, scalar) for flat in flats):
            return scalar
    names = ", ".join(name for name, _ in named)
    raise _segyrs.SegyrsValueError(f"{named[0][0]}: {names} do not fit one SEG-Y scalar")


def _exact_raw_chunk(flat: np.ndarray, scalar: int) -> bool:
    raw = flat * (-scalar) if scalar < 0 else flat / scalar
    whole = np.rint(raw)
    tol = np.maximum(1e-6, np.abs(raw) * (4.0 * np.finfo(np.float64).eps))
    return bool(
        np.all(np.isfinite(raw))
        and np.all(np.abs(raw - whole) <= tol)
        and np.all((whole >= -_I32 - 1) & (whole <= _I32))
    )


def _exact_raw(values: np.ndarray, scalar: int) -> bool:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size > 256:
        if not _exact_raw_chunk(flat[:256], scalar):
            return False
        return _exact_raw_chunk(flat[256:], scalar)
    return _exact_raw_chunk(flat, scalar)
