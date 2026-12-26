# Reading and geometry

Import `segyrs` to open SEG-Y files lazily and return NumPy arrays. NumPy is the only Python runtime dependency, with no pandas, xarray, dask, or matplotlib required.

This guide covers opening files, geometry inference, label and position selection, coordinates, headers, and error classes. Other guides cover [writing and editing](writing.md), [processing at scale](manipulation.md), [sample formats](formats.md), [cloud and Zarr](cloud-and-zarr.md), and [viewer and benchmarks](viewer.md).

The code blocks below run against `survey.sgy` from the [quick start](index.md#quick-start): inlines 1000 to 1049, crosslines 2000 to 2059, and 200 samples at 4 ms.

## Open a SEG-Y file

```python
import segyrs

vol = segyrs.open("survey.sgy")
```

```text
segyrs.open(
    path,                 # path-like, including non-ASCII paths, or a URL
    *,
    storage_options=None, # URLs only: object-store and read-cache keys
    sample_format=None,   # overrides the binary-header code
    endian=None,          # None detects; "big", "little", or "pairwise"
    gain=None,            # required for format 4: "rev0" or "rev2"
    inline_byte=189,      # int32
    crossline_byte=193,   # int32
    offset_byte=37,       # int32
    header_map=None,      # extra or replacement fields
    dead_trace=None,      # None: every stored trace is live
    depth=False,          # vertical dimension name
    scan="auto",          # "auto" or "full": how many trace headers open reads
    index_cache=None,     # directory for header-index sidecars (local paths)
)
```

Pass a filesystem path or an object-store URL (`s3://`, `gs://`, `az://`, `abfs(s)://`, `http(s)://`, `file://`) as `path`. Local files are memory-mapped automatically, falling back to positional reads if mapping fails. Remote URLs run through Rust `object_store` configured by `storage_options`; see [Cloud and Zarr](cloud-and-zarr.md).

Leave `endian=None` to inspect the rev 2 byte-order signature at binary-header bytes 3297-3300 before reading other multi-byte words. A zero signature or `01 02 03 04` selects big-endian, `04 03 02 01` selects little-endian, and `02 01 04 03` selects pairwise byte-swapped order. `attrs["source_endian"]` records `"big"`, `"little"`, or `"pairwise"`.

Pass `gain="rev0"` (`value * 2^gain`) or `gain="rev2"` (`value * 2^-gain`) when opening format 4 files; omitting `gain` raises `Format4NeedsGain`. Pass `sample_format` using any name from [Sample formats](formats.md) to override a wrong binary-header code while keeping the original code in `attrs["binary_format_code"]`.

Opening reads the textual header, the 400-byte binary header, and the trace-header bytes needed for geometry. No sample bytes are read until you call `.numpy()`, a kernel, or `.plot()`. Extended textual blocks (bytes 3505-3506, or `-1` terminated by `((SEG: EndText))`) decode only after the trace layout is verified against the file size.

### Scan modes and `index_cache`

A full header scan touches one 240-byte header per trace, which reads most 4 KB pages on a typical file. `scan="auto"` avoids that cost on large regular grids:

- On a local file with more than 4096 traces, `open` samples trace boundaries plus the last trace and 1024 evenly spaced headers. If they fit a regular constant-step grid, `open` assumes that grid and sets `vol.geometry.source` to `"assumed"`.
- Every subsequent read verifies the inline, crossline, offset, and trace length of every trace it touches. A mismatch raises `GeometryAssumptionError` with the trace index and both keys, and returns no samples. Reopen with `scan="full"` to read the true layout.
- Accessing `vol.headers`, `vol.coords`, `dead_trace="trace_id"`, `to_zarr`, or `segyrs.view` verifies all headers once.
- Small files, irregular files, non-uniform grids, single lines, and all URLs run a full scan automatically.

Pass `scan="full"` to read and verify every trace header at open. The scanner keeps only the extracted header columns in memory and advises the OS to release mapped pages as it goes.

Pass `index_cache=directory` on local files to persist the scanned header columns in `directory/<hash>.segyrs-index`. Later `scan="auto"` opens reload the sidecar (`vol.geometry.source == "index_cache"`) after checking file size, modification time, and header fingerprints. A stale or damaged sidecar is ignored and rebuilt silently.

### Dead traces and custom headers

By default (`dead_trace=None`), every stored trace is live, including all-zero traces. Pass `dead_trace="trace_id"` to mark traces with trace identification code 2 as dead, or pass a boolean array of length `n_traces` (`True` where dead).

Pass `header_map={"name": (byte, dtype)}` or `{"name": byte}` (for `int32`) to add or remap trace-header fields. Supported dtypes are `int8`, `int16`, `int32`, `int64`, `uint16`, `uint32`, and `float64`. Use `inline_byte`, `crossline_byte`, and `offset_byte` to point the three grid keys at non-standard byte offsets.

## Select data with `Volume`

`Volume` is a lazy labelled view. `sel` selects by label and `isel` selects by 0-based position; both return a new `Volume` without decoding samples. Call `.numpy()` to materialize only the current selection, or `.item()` on a 0-d scalar selection.

```python
vol.dims        # ("inline", "crossline", "time"), with "offset", or ("trace", "time")
vol.coords
vol.attrs
vol.sel(inline=1010, crossline=2020)
vol.isel(inline=slice(0, 3))       # three positions
vol.isel(inline=0, crossline=0, time=0).item()   # one sample
vol.numpy()                        # the current selection only
```

Layout rules depend on the inferred geometry:

- **Complete monotonic grids with constant fold** use dimensions `(inline, crossline, time)` or `(inline, crossline, offset, time)`. Pass `depth=True` to rename `time` to `depth`. `geometry.kind` is `"inline_major"`, `"crossline_major"`, or `"offset_major"`.
- **Sparse, unsorted, varying-fold, or unstructured files** keep file trace order as `(trace, time)` or `(trace, depth)`. `inline`, `crossline`, and `offset` stay as coordinates along `trace`, and `geometry.missing_pairs` lists absent grid slots on sparse files.
- Open builds an `(inline, crossline)` lookup index so `sel(inline=..., crossline=...)` finds matching traces directly on unsorted files.
- Duplicate `(inline, crossline)` keys raise `DuplicateKey`. An absurd coordinate span that dwarfs the trace count raises `GeometryError` before allocating.

Label slices in `sel` are inclusive at both ends (`slice(1010, 1020)` includes 1020), and `method="nearest"` picks the closest label. A slice step counts integer positions.

### Read scattered traces in one call

Use `sel_points` or `isel_points` when reading scattered trace locations instead of looping over `isel(...).numpy()`:

```python
pts = vol.sel_points(inline=[1010, 1012, 1040], crossline=[2003, 2007, 2007])
pts.dims                                    # ("point", "time"), plus any dim left out
pts.numpy()                                 # one parallel decode, GIL released
vol.isel_points(inline=[0, 2], crossline=[5, 1])
vol.isel_points(trace=[17, 3, 999])         # file trace numbers in file order
```

`sel_points` and `isel_points` pair the coordinate lists element by element and decode all requested traces in one parallel Rust call. `vol.traces_read` tracks how many traces have been decoded so far (0 immediately after open).

## Attributes, coordinates, and headers

File metadata lives in `vol.attrs` and survives `sel` and `isel`:

```python
vol.numpy().dtype                 # int8/16/32/64, uint8/16/32/64, float32, or float64
vol.attrs["sample_format"]        # for example "ibm_float32"
vol.attrs["source_endian"]        # "big", "little", or "pairwise"
vol.attrs["revision"]             # "0", "1", "2.0", "2.1"
vol.attrs["textual_header"]       # list of 80-character cards, 40 per block
vol.attrs["textual_encoding"]     # per block, "ascii" or "ebcdic"
vol.attrs["chunk_shape"]          # whole traces, on-disk order
vol.attrs["measurement_system"]   # "meters", "feet", or None
vol.attrs["binary_format_code"]   # original code in the binary header
```

Amplitudes are never masked or rescaled automatically. Coordinates apply SEG-Y scalars (`scalco` for map coordinates, `scalel` for elevations) into `float64` arrays while preserving the raw header integers with a `_raw` suffix:

```python
vol.coords["time"]        # delay + i * interval, integer microseconds
vol.coords["cdp_x"]       # float64 after scalco
vol.coords["cdp_x_raw"]   # int32 header word beside the scaled coordinate
vol.coords["trace_mask"]  # bool, True for live traces
```

A positive scalar multiplies, a negative scalar divides, and zero means 1. The vertical `time` axis equals `delay + i * interval` in microseconds from trace 0's delay (bytes 109-110 with time scalar bytes 215-216). If delay varies across traces, a per-trace `delay` coordinate is added without shifting samples. Nonzero recording timestamps add a `datetime64[ns]` `timestamp` coordinate. Nonzero rev 2.1 `float64` offsets in trace header extension 1 become `coords["offset"]` while bytes 37-40 stay in `offset_raw`.

Access raw trace-header columns lazily through `vol.headers`:

```python
vol.headers                 # dict of read-only NumPy arrays, decoded on first access
vol.headers["inline"]
vol.headers["crossline"]
vol.header_table()          # all columns packed into one structured array
vol.header_bytes(0)         # raw 240-byte trace header of file trace 0
vol.geometry
vol.binary_header           # parsed binary header fields as a dict
vol.textual_header_bytes    # raw 3200-byte textual blocks
vol.binary_header_bytes     # raw 400-byte binary header (bytes 3200:3600)
```

Accessing one column (`vol.headers["cdp_x"]`) decodes only that column in parallel across all cores. Calling `values()`, `items()`, or `header_table()` decodes all remaining columns in one parallel pass.

```python
vol.geometry.kind           # "inline_major" | "crossline_major" | "offset_major" | "unsorted" | "sparse" | "unstructured"
vol.geometry.inline_byte    # default 189
vol.geometry.crossline_byte # default 193
vol.geometry.offset_byte    # default 37
vol.geometry.missing_pairs  # absent (inline, crossline) pairs on sparse files
vol.geometry.axes           # slowest grid axis first; empty when not a sorted grid
vol.geometry.source         # "scan", "assumed", or "index_cache"
```

## Interoperability protocol (`__minetypes__`)

`Volume.__minetypes__(budget=None)` returns a protocol version 1 dictionary (`seismic_volume` for 3D post-stack grids or `prestack_volume` for 4D grids and `(trace, time)` volumes, with `sample_unit="us"`). It checks `budget` before allocating `vol.nbytes` and copies the current selection into `data`. `segyrs.create(path, obj, sample_format=...)` accepts any `seismic_volume` or `prestack_volume` protocol object or dict directly.

## Quick overview of writing, streaming, viewing, and cloud

You can chain selections into writes, streaming kernels, built-in plots, and Zarr v3 export:

```python
import numpy as np

vol.sel(inline=slice(1010, 1020), time=slice(0, 400_000)).to_segy("crop.sgy")
vol.to_segy("ieee.sgy", sample_format="ieee_float32")

cube = np.zeros((4, 5, 100), np.float32)
x = np.tile(500_000.0 + 12.5 * np.arange(5), (4, 1))
segyrs.create("new.sgy", cube, sample_format="ibm_float32", sample_interval_us=4000,
              inline=[10, 11, 12, 13], crossline=[1, 2, 3, 4, 5],
              headers={"cdp_x": x, "scalco": -100})
segyrs.validate("new.sgy")
with segyrs.edit("new.sgy") as ed:
    ed.set_header("cdp", np.arange(ed.n_traces))
    ed.write_traces(np.ones((2, ed.n_samples), np.float32), first=10)
```

```python
vol.sel(time=400_000)
horizon = np.full((50, 60), 400_000.0)
vol.slice_horizon(horizon, above=5, below=5)
vol.filter(offset=(-500, 500), cdp=[1, 2, 3])
vol.stats()
vol.rms()
vol.clip(-2.0, 2.0, "clipped.sgy")
vol.resort("sorted.sgy", by=["crossline", "inline"])
vol.to_regular(fill=0)
vol.to_regular("dense.sgy")
vol.sel(inline=slice(1000, 1024)).to_segy("a.sgy")
vol.sel(inline=slice(1025, 1049)).to_segy("b.sgy")
segyrs.concat([segyrs.open("a.sgy"), segyrs.open("b.sgy")], "c.sgy")
```

```python
pic = vol.sel(inline=1003).plot(vmin=-2, vmax=2, colormap="seismic")
pic.save("inline1003.png")
vol.isel(inline=5).plot(wiggle_every=20)
vol.to_zarr("out.zarr")
```

<!-- doc-block: no-run, opens a window and waits until it is closed -->
```python
segyrs.view(vol)
segyrs.view("survey.sgy", vmin=-2, vmax=2)
```

<!-- doc-block: no-run, needs an object store and its credentials -->
```python
remote = segyrs.open("s3://bucket/survey.sgy", storage_options={"aws_region": "eu-west-1"})
remote.to_zarr("s3://bucket/out.zarr")
```

## Errors

Every exception subclasses `segyrs.SegyrsError` and pickles cleanly across worker processes. Filesystem failures subclass both `segyrs.SegyrsIOError` and `OSError` (`PathNotFoundError` is a `FileNotFoundError`, `PathPermissionError` is a `PermissionError`, and `PathIsDirectoryError` is an `IsADirectoryError`). A missing axis label raises `KeyError` showing the valid range.

| Class | Raised when |
| --- | --- |
| `GeometryError` | Grid span dwarfs trace count, or you select a grid dimension absent from this `Volume`. |
| `GeometryAssumptionError` | A trace header contradicts the grid assumed by `scan="auto"`. Reopen with `scan="full"`. |
| `SegyrsValueError` | Also a `ValueError`: invalid field name, unordered `clip` bounds, or wrong `chunks` length. |
| `BudgetError` | Also a `MemoryError`: required bytes exceed `budget`. Raised before allocation. |
| `DuplicateKey` | Two traces share the same grid slot. |
| `EndianMismatch` | Rev 2 byte-order signature disagrees with decoded header sizes or explicit `endian`. |
| `SampleCountMismatch` | File size does not equal headers plus `n_traces * stride`. Reports file length, expected length, and remainder. |
| `NonUniformTraceLength` | A trace header's sample count disagrees with the binary header stride. |
| `TraceLengthError` | A trace byte length or in-place sample array disagrees with the file's sample count. |
| `FormatChangeError` | An in-place edit attempts to change layout/format, or `concat` receives incompatible files. |
| `HeaderValueError` | A written header value or scaled float does not fit its field width. |
| `SampleValueError` | A sample cannot be stored in the target format without loss (for example NaN in IBM or a fraction in int16). |
| `SpecError` | Inconsistent write specification, such as `sample_interval_us=0` with traces. |
| `ValidationError` | `segyrs.validate` found structural errors, listed in `err.problems`. |
| `Format4NeedsGain` | Format code 4 opened without `gain="rev0"` or `gain="rev2"`. |
| `UnknownFormat` | Unassigned or unknown binary-header format code with no `sample_format=` override. |
| `TruncatedError` | File ends before the 3600-byte header, extended textual blocks, or `EndText` stanza. |
| `NotSegyError` | Input is not SEG-Y (Seismic Unix files are named explicitly). |
| `UnsortedCoordinate` | Rust `PlaneSpec::x_coord` received a non-monotonic coordinate axis without `sort=True`. |

Trailing padding bytes after the last whole trace raise `SampleCountMismatch` because `segyrs` refuses to guess between padding and truncation. When you know extra bytes are padding, copy the file and truncate the copy to the `expected` byte length reported in the error message.
