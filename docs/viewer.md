# Viewer and benchmarks

`segyrs` renders seismic sections in Rust with no matplotlib dependency. Built-in PNG rendering (`Volume.plot` and Jupyter display) ships in the standard wheel, while the experimental interactive native window (`segyrs.view`) builds from a repository checkout. This page covers both rendering paths and summarizes measured benchmarks against `segyio`.

## Built-in PNG rendering (`Volume.plot`)

Call `.plot()` on any 2D selection (inline section, crossline section, gather, time slice, or contiguous slice window) to get a `segyrs.Picture`:

```python
import segyrs

vol = segyrs.open("survey.sgy")
pic = vol.sel(inline=1020).plot(vmin=-2, vmax=2, colormap="seismic", width=640, height=400)
pic.save("inline1020.png")
assert pic.traces_read == 60
```

`Picture` exposes `png` (raw PNG bytes), `text` (a one-line summary of the drawn plane, grid, clip, and colormap), `note` (wiggle fallback or decimation note, if any), and `traces_read`. In Jupyter notebooks, both `Picture` and `Volume` display inline via `_repr_mimebundle_`. Plotting a 3D or 4D `Volume` directly draws the first slice along the slowest axis without reading the rest of the cube.

### Display options and binning

| Option | Values / default | Behavior |
| --- | --- | --- |
| `width`, `height` | `800`, `480` | Plot area in pixels. |
| `vmin`, `vmax` | `None` | Symmetric clip magnitude `max(|vmin|, |vmax|)`. When omitted, uses the symmetric 98th percentile of `|v|` over live finite samples in the drawn view. |
| `colormap` | `"grey"` (default), `"seismic"`, `"amber"` | 256-entry built-in LUT. |
| `polarity` | `"normal"` (default), `"reversed"` | `"reversed"` negates sample values before colormap lookup. |
| `gain` | `1.0` | Scalar multiplier applied before clipping. |
| `wiggle` | `None`, `"off"`, `"line"`, `"area"` | Wiggle lines or filled positive lobes. |
| `wiggle_every` | `1` | Draws one trace in `N` (implies `wiggle="line"`), decimating density underneath too. |
| `density` | `True` | Toggle background density image under wiggles. |

The renderer reads only the traces and vertical window visible in the plane. When more traces or samples than pixels fall into one pixel cell, the renderer keeps the sample of largest absolute amplitude so thin reflectors survive zoom-out. Dead traces (from `dead_trace="trace_id"` or a bool mask) and non-finite values stay out of the p98 clip calculation and render as a grey hatch.

Wiggles require at least 3 pixels per trace. When traces are denser than that, `plot()` falls back to density and explains why in `pic.note` (for example suggesting `wiggle_every=4`). Stepped selections such as `isel(crossline=slice(0, 1000, 10))` read and draw only the kept traces.

## Native viewer window (`segyrs.view`)

`segyrs.view(volume_or_path, ...)` opens an interactive native window (eframe on wgpu, with a softbuffer CPU fallback when no GPU adapter exists or `SEGYRS_VIEW_RENDERER=cpu`). It is experimental and lives in the `segyrs-view` extension, which is not part of the 0.1.0 PyPI wheel. Build it from a repository checkout with `mise run build`; see [Install](install.md#native-viewer-window-from-a-checkout).

<!-- doc-block: no-run, opens a window and waits until it is closed -->
```python
segyrs.view(vol, colormap="seismic", gain=1.2)
segyrs.view("survey.sgy", renderer="cpu")
```

The window starts on the selection you pass, releases the GIL while open, closes on Ctrl-C (`KeyboardInterrupt`), and returns `"gpu"` or `"cpu"`. On headless machines with no display, `segyrs.view` raises `SegyrsError`; use `Volume.plot()` there. Changing clip, gain, polarity, or colormap in the toolbar updates GPU uniforms without rereading trace bytes.

## Measured benchmarks against `segyio`

Every figure below comes directly from the benchmark harness in [`benchmarks/`](https://github.com/cratongen/segyrs/tree/main/benchmarks). Nothing is extrapolated across machines, and rows where `segyio` is faster are reported alongside the reason.

### Test environment and method

| Item | Setting |
| --- | --- |
| Date | 2026-11-17 (segyrs 0.1.0 checkout, UTC-3) |
| Machine | Intel i9-13980HX, 32 threads, 30 GB RAM, Micron 2400 NVMe |
| Scripts | `bench_vs_segyio.py`, `bench_write_vs_segyio.py`, `bench_irregular.py`, `check_irregular.py` |
| Baseline | segyio 1.9.15 with NumPy 2.5.5 on Python 3.13 (`f.mmap()` enabled for tuned regular runs; `ignore_geometry=True` + `f.mmap()` on irregular files) |
| Rounds | Fresh Python subprocess per run; 5 alternating rounds per row (3 for whole cube), median reported |
| Cold vs warm | Cold evicts page cache with `POSIX_FADV_DONTNEED` and times open + operation; warm preloads the file and times the operation |

### Regular 3D grids (`segyio` tuned with `mmap`)

Synthetic 1000 x 1000 x 1000 Matérn cubes (`bench_vs_segyio.py`, `SEGYIO_MMAP=1`). Ratio is `segyio / segyrs` (> 1 means `segyrs` is faster).

**IEEE float32, big-endian, inline-sorted (4.24 GB)**

| Operation | Cold segyio | Cold segyrs | Cold ratio | Warm segyio | Warm segyrs | Warm ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 0.2965 s | 0.0335 s | 8.8x | 0.0059 s | 0.0039 s | 1.5x |
| One inline (1000 traces) | 0.2663 s | 0.0414 s | 6.4x | 0.0014 s | 0.0020 s | 0.7x |
| One crossline (1000 traces) | 1.0386 s | 0.0420 s | 24.7x | 0.0042 s | 0.0017 s | 2.4x |
| Time slice (all traces) | 1.6577 s | 1.4742 s | 1.1x | 0.0975 s | 0.0447 s | 2.2x |
| One header column (`cdp_x`) | 1.6299 s | 1.4338 s | 1.1x | 0.0889 s | 0.0421 s | 2.1x |
| 1000 random traces, one call each | 1.0593 s | 0.6743 s | 1.6x | 0.0097 s | 0.0140 s | 0.7x |
| Whole cube into NumPy | 2.0625 s | 1.6225 s | 1.3x | 0.8441 s | 0.2505 s | 3.4x |

**IBM float32, big-endian, crossline-sorted (4.24 GB)**

| Operation | Cold segyio | Cold segyrs | Cold ratio | Warm segyio | Warm segyrs | Warm ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 0.2657 s | 0.0267 s | 10.0x | 0.0059 s | 0.0034 s | 1.7x |
| One inline (1000 traces) | 1.1854 s | 0.0412 s | 28.8x | 0.0046 s | 0.0019 s | 2.4x |
| One crossline (1000 traces) | 0.2708 s | 0.0440 s | 6.2x | 0.0024 s | 0.0019 s | 1.3x |
| Time slice (all traces) | 1.5502 s | 1.4134 s | 1.1x | 0.0826 s | 0.0425 s | 1.9x |
| One header column (`cdp_x`) | 1.6083 s | 1.3679 s | 1.2x | 0.0744 s | 0.0419 s | 1.8x |
| 1000 random traces, one call each | 1.0392 s | 0.7831 s | 1.3x | 0.0108 s | 0.0152 s | 0.7x |
| Whole cube into NumPy | 2.9078 s | 1.6278 s | 1.8x | 1.7055 s | 0.2826 s | 6.0x |

Without `f.mmap()` (default `segyio`), `segyio`'s warm time slice and header column drop to 0.34 s to 0.54 s (8.7x to 12.8x slower than `segyrs`), and warm whole-cube IBM decode takes 2.1366 s against 0.2768 s (7.7x).

### Writing and in-place editing

Measured on a 1,000,000-trace x 100-sample IEEE file (0.64 GB, `bench_write_vs_segyio.py`, 5 alternating rounds, synced to disk):

| Operation | segyio | segyrs | Ratio |
| --- | ---: | ---: | ---: |
| Copy whole file to new SEG-Y (same format, synced) | 24.647 s | 0.349 s | 70.6x |
| Set `offset` header on every trace in place (synced) | 3.975 s | 0.486 s | 8.2x |

### Irregular files and correctness

Tested across four irregular files (`bench_irregular.py`, `check_irregular.py`): `sparse_holes` (637,995 traces, 35% empty), `unsorted` (1,000,000 shuffled traces), `prestack_varfold` (2,025,842 varying-fold traces), and `regular_one_bad` (1,000,000 traces with one corrupted crossline header near the middle).

- With geometry enabled, `segyio` refuses `sparse_holes`, `unsorted`, and `prestack_varfold`, and opens `regular_one_bad` as a regular grid without warning about the corrupted header.
- `segyrs` opens all three irregular files accurately as `(trace, time)` with full `(inline, crossline)` selection. On `regular_one_bad`, `scan="auto"` catches the corrupted trace header during read and raises `GeometryAssumptionError` naming the trace and both keys; `scan="full"` opens the true sparse layout.
- Using `index_cache` cuts cold open times on irregular files from 0.239 s to 0.094 s (`sparse_holes`), 0.313 s to 0.094 s (`unsorted`), and 0.636 s to 0.220 s (`prestack_varfold`), making cold single-inline reads faster than `segyio` with `ignore_geometry=True`.

### Where `segyio` is faster

- **Warm single-trace loops**: calling `vol.isel(...).numpy()` 1000 times in a Python loop crosses the Python-Rust boundary and allocates a `Volume` on each iteration (0.0140 s vs 0.0097 s warm). Use `vol.sel_points(...)` or `vol.isel_points(trace=...)` to decode all scattered traces in one parallel Rust call.
- **Cold open of irregular files without `index_cache`**: `segyio` with `ignore_geometry=True` reads no trace headers at open (0.003 s), deferring the scan until you search for an inline. `segyrs` scans headers up front (or loads them from `index_cache`).
- **Cold sequential read of all traces on an irregular file**: `segyio`'s `f.trace.raw[:]` is slightly faster cold than `vol.numpy()` on `(trace, time)` volumes.
