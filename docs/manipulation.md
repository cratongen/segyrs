# Processing at scale

Whole-volume operations in `segyrs` run as parallel Rust kernels (`segyrs::ops`) with the GIL released. Operations that write output files stream through double-buffered chunks sized to a RAM budget, so files larger than memory process without exhausting RAM.

## The RAM budget

Every streaming and dense-allocation call accepts `budget`:

- `budget=None` (default): half of currently available RAM (cgroup-aware `MemAvailable` on Linux, available physical and commit headroom on Windows, installed RAM on macOS).
- `budget=int`: explicit byte limit.
- `budget=float` in `(0, 1]`: fraction of available RAM.

If an operation cannot fit inside `budget`, `segyrs` raises `BudgetError` (also a `MemoryError`) naming both the required bytes and the budget before allocating memory. Streaming operations keep at most two chunk buffers alive so worker threads decode the next chunk while the writer flushes the current one.

## Python operations

Every method runs on a `Volume` selection, except `resort` and `segyrs.concat` which operate on whole files (`to_segy` a selection first when needed). `stats`, `rms`, `clip`, and `to_regular` operate on whole traces (no vertical crop).

| Python call | Returns | Streaming / memory behavior |
| --- | --- | --- |
| `vol.sel(time=t)` or `vol.isel(time=i)` | `Volume` | Reads exactly one sample per trace. |
| `vol.slice_horizon(horizon, *, above=0, below=0)` | `(values, valid)` | Reads `above + 1 + below` samples around one pick per trace. |
| `vol.filter(**conditions)` | `(trace, time)` `Volume` | Scans only referenced header columns in parallel; reads zero samples. |
| `vol.sel(...).to_segy(path, *, rezero_time=False, budget=None)` | `None` | Streams raw trace bytes inside `budget` and shifts recording delay. |
| `vol.resort(path, by=("inline", "crossline"), *, descending=False, strategy="auto", sorting_code=None, tmp_dir=None, budget=None)` | `dict` | Sorts by header keys using in-memory, gather, or external k-way merge. |
| `vol.to_regular(*, fill=0.0, budget=None)` | `(data, mask, coords)` | Builds dense array in RAM only if it fits `budget`. |
| `vol.to_regular(path, *, fill=0.0, budget=None)` | `{"cells", "filled"}` | Streams dense grid to SEG-Y; empty slots become dead traces (`trace_id=2`). |
| `segyrs.concat(volumes_or_paths, path, *, budget=None)` | `int` (traces written) | Verifies identical layout, then streams raw trace bytes. |
| `vol.stats()` | `dict` | Deterministic pairwise reduction across all finite samples. |
| `vol.rms()` | `np.ndarray` | Per-trace RMS over finite samples. |
| `vol.clip(lo, hi, path, *, budget=None)` | `int` (samples changed) | Streams traces to disk, keeping source format and clamping outliers. |

```python
import numpy as np
import segyrs

vol = segyrs.open("survey.sgy")
horizon = np.full((50, 60), 400_000.0)
values, valid = vol.slice_horizon(horizon, above=5, below=5)
summary = vol.stats()
rms_map = vol.rms()
assert valid.all() and rms_map.shape == (50, 60) and summary["count"] == 50 * 60 * 200
```

## Windows, filtering, and cropping

**Time slices and horizon windows.** `sel(time=t)` reads one sample per trace by positional read. `slice_horizon(horizon, above=a, below=b)` takes one vertical value per trace in the units of `coords["time"]` (microseconds) and extracts `a + 1 + b` samples around the nearest index. Out-of-bounds samples and `NaN` picks return `0` with `valid == False`.

**Header filtering.** `vol.filter(**conditions)` combines predicates with logical AND across all cores. Pass `field=(lo, hi)` or `field=slice(lo, hi)` for an inclusive range (`None` leaves an end open), or pass a scalar, list, or array for membership testing. Only the named header columns are scanned.

**Cropping.** `vol.sel(...).to_segy(path)` copies trace headers byte for byte without renumbering lines. When you slice vertically (`start..stop`), `to_segy` updates the trace sample count and adjusts the recording delay (bytes 109-110, using bytes 215-216 time scalar when needed) by `start * interval`. Pass `rezero_time=True` to zero the delay instead.

## Resorting large files

`vol.resort(path, by=...)` reads only the sort key columns, packs order-preserving 64-bit sort keys (inverting descending keys), and sorts `(keys, trace_index)` in parallel with ties preserving file order. That key table costs `n_traces * (8 * len(by) + 8)` bytes against `budget`.

Trace bytes then move via one of three strategies (`strategy="auto"` chooses automatically and reports which ran in the returned dict):

- `"memory"`: reads sequentially and reorders in RAM when twice the trace data fits `budget`.
- `"gather"`: reads each output chunk trace by trace in parallel with no temporary file. Used by `"auto"` when already sorted or on non-rotational SSD/NVMe storage.
- `"external"`: builds sorted runs in one temporary file and performs a parallel k-way merge under `budget`, deleting the run file on exit. Used by `"auto"` on rotational disks or unknown storage media.

Measured on a shuffled 2.16 GB IEEE float32 file (512 x 512 x 2000 random samples, 256 MiB budget, 32-thread NVMe host, medians of 3 interleaved rounds, discarding output bytes):

| Strategy | Cold | Warm |
| --- | ---: | ---: |
| `external` (529 runs) | 1.82 s | 1.36 s |
| `gather` | 0.65 s | 0.15 s |

## Regularizing sparse grids

Opening a sparse or varying-fold file never allocates a dense cube. Call `to_regular` when you need a regular grid:

- In-memory (`vol.to_regular(fill=0.0)`): returns `(data, mask, coords)` where `mask` is `False` on missing slots and `data` holds `fill` there. Checks total allocation against `budget` first.
- Streamed (`vol.to_regular("dense.sgy", fill=0.0)`): streams the dense grid to disk using at most two chunk buffers. Existing traces copy byte for byte. Empty slots become dead traces (`trace_id=2`) with `fill` samples and `cdp_x`/`cdp_y` fitted by least-squares affine regression on `(inline, crossline)` in the first trace's `scalco`.

## Concatenation, statistics, and clipping

`segyrs.concat(files, path)` checks that sample format, sample interval, sample count, byte order, and trace-header length match across all inputs before writing. Any mismatch raises `FormatChangeError` with no implicit casting. Output inherits the first file's textual and binary headers.

`vol.stats()` reduces each trace in two passes while in cache and merges 1 MiB groups using Chan, Golub, and LeVeque's pairwise update in a fixed order, so `mean`, `std`, `variance`, and `rms` are independent of thread count. `NaN` and infinite values are counted separately and excluded from finite summaries.

`vol.clip(lo, hi, path)` streams traces to disk in the source format. Samples inside `[lo, hi]` keep their exact bytes; samples outside clamp to the nearest representable value inside `[lo, hi]` in the source encoding.

## Limits

- Pairwise byte-order files with odd sample widths (`int8`, `int24`, `uint8`, `uint24`) cannot be vertically cropped, clipped, or streamed to a regular file because byte pairs straddle sample boundaries. Reading windows and in-memory `to_regular` still work.
- Format 4 (fixed-point with gain) cannot be clipped or filled because `segyrs` does not encode format 4.
- The sort key table (`resort`) and dense-grid trace index (`to_regular`) must fit inside `budget`.
