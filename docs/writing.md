# Writing and editing

`segyrs` provides four write operations in Python: `segyrs.create` for new files from arrays or protocol objects, `Volume.to_segy` for copies and crops, `segyrs.edit` for in-place updates, and `segyrs.validate` for structural verification. All four run on the Rust `segyrs::write` engine with the GIL released.

## Create a new SEG-Y file

Pass a 2D `(trace, time)`, 3D `(inline, crossline, time)`, or 4D `(inline, crossline, offset, time)` array to `segyrs.create`. Both `sample_format` and `sample_interval_us` are required keyword arguments because `segyrs` never guesses a format or truncates a fractional microsecond interval.

```python
import numpy as np
import segyrs

cube = np.zeros((4, 5, 100), dtype=np.float32)
x = np.tile(500_000.0 + 12.5 * np.arange(5), (4, 1))
n_bytes = segyrs.create(
    "written.sgy",
    cube,
    sample_format="ibm_float32",
    sample_interval_us=4000,
    inline=[10, 11, 12, 13],
    crossline=[1, 2, 3, 4, 5],
    headers={"cdp_x": x, "scalco": -100},
    text=["C 1 SYNTHETIC CUBE", "C 2 CDP X IN METRES, SCALCO -100"],
)
assert n_bytes > 0
```

Axis labels (`inline`, `crossline`, `offset`) default to `1..n` on 3D and 4D arrays and take one value per trace on 2D arrays. `headers` accepts standard field names or `(byte, dtype)` tuples, with one value per trace or one scalar for all traces. Float coordinates (`cdp_x`, `cdp_y`, `source_*`, `group_*`) are scaled automatically by `scalco` in the same mapping, and elevations by `scalel`. A value that the scalar cannot represent as an exact integer raises `HeaderValueError` rather than rounding silently.

`text` accepts a newline-delimited string or up to 40 card strings and writes them as EBCDIC. `create` writes rev 1 by default, upgrading to rev 2.1 when you request little-endian or pairwise byte order, more than 65,535 samples or microseconds, or extra trace-header blocks.

`segyrs.create` also accepts any `__minetypes__` `seismic_volume` or `prestack_volume` protocol object or dict. In that mode the protocol object supplies coordinates, headers, and sample interval.

## Copy, crop, and convert with `Volume.to_segy`

`Volume.to_segy` writes the current selection in the source file's axis order and sample format. An unselected volume copies byte for byte without decoding samples, so IBM float stays IBM bit for bit.

```python
vol = segyrs.open("survey.sgy")
vol.sel(inline=slice(1010, 1020), time=slice(0, 400_000)).to_segy("cropped.sgy")
vol.to_segy("converted.sgy", sample_format="ieee_float32", endian="little")
```

When you crop vertically with a contiguous increasing `time` slice, `to_segy` shifts each trace's delay recording time (bytes 109-110) by `start * interval` so kept samples keep their true two-way time. Pass `rezero_time=True` to write zero delay instead. Without a format or byte-order change, `to_segy` streams raw bytes inside `budget` (`None` uses half of available RAM). Pass `sample_format=` or `endian=` to convert explicitly.

### Sample format rules

Each target format enforces strict value rules before touching disk:

- Floating targets (`ibm_float32`, `ieee_float32`, `ieee_float64`) round to nearest, ties to even. Finite values outside the target range raise `SampleValueError`. NaN is rejected for IBM float and format 4.
- Integer targets (`int8`, `int16`, `int24`, `int32`, `int64`, and unsigned types) accept only exact whole numbers in range. Fractions, NaN, infinities, and out-of-range values raise `SampleValueError` with no silent clamping or truncation.

### IBM float encoding

IBM System/360 single-precision float stores a sign bit, a 7-bit excess-64 base-16 exponent, and a 24-bit fraction. Because up to three leading fraction bits can be zero, converting `float32` to IBM retains 21 to 24 significant bits (relative error at most `2^-21`). Every normalized IBM word that decodes to a normal `float32` re-encodes back to the exact same 32-bit word. Both properties are verified exhaustively across all `2^32` bit patterns by `mise run test-ibm-exhaustive`.

### Atomic file publishing

`create` and `to_segy` write to a temporary file in the destination directory, preallocate the final size where supported, write encoded buffers in parallel, call `fdatasync`, atomically rename over the destination, and `fsync` the directory. On any error, the temporary file is removed and the destination stays untouched. Pass `sync=False` to skip durability flushes on scratch files.

## Edit headers and samples in place

Use `segyrs.edit(path)` as a context manager to update headers, textual cards, binary header metadata, or trace samples without rewriting the whole file. Every call validates all inputs before writing a byte, and leaving the `with` block calls `fdatasync` once.

```python
with segyrs.edit("written.sgy") as ed:
    ed.set_header("cdp", np.arange(1, ed.n_traces + 1))
    ed.write_traces(np.ones((2, ed.n_samples), dtype=np.float32), first=2)
```

| Method | Action |
| --- | --- |
| `set_header(field, values, *, traces=None, scalars=None)` | Write one header field on all traces or on `traces`. Pass `scalars` to encode float coordinates. |
| `set_headers(mapping, *, traces=None, scalars=None)` | Write multiple fields in one pass. Include `scalco` or `scalel` in `mapping` when encoding coordinates. |
| `write_traces(samples, first=0)` | Overwrite one trace (1D) or consecutive traces (2D), encoded in the file's existing format. |
| `write_binary_header(data)` | Replace the 400-byte binary header. Layout changes raise `FormatChangeError`. |
| `write_textual_block(index, data)` | Replace one 3200-byte textual block (0 is the primary block). |
| `sync()`, `close()` | Flush edits explicitly or close without syncing. |

An in-place edit can never change sample format, sample count, trace count, byte order, or extra trace-header blocks. Attempting any layout change raises `FormatChangeError`, and passing a sample array with the wrong length raises `TraceLengthError` before writing. For traces up to 16 KiB, `Editor` patches consecutive runs in memory and writes them back in bulk; for wider traces it issues one positional write per trace.

## Validate structure

`segyrs.validate(path)` verifies file structure without decoding samples:

```python
layout = segyrs.validate("written.sgy")
assert layout["n_traces"] == 20 and layout["n_samples"] == 100
```

`validate` checks that the sample format code is known, textual blocks are whole 3200-byte blocks properly terminated, total file length equals headers plus `n_traces * stride`, sample count and interval are nonzero when traces exist, revision and fixed-length codes are valid, and every trace header's sample count is zero or matches the binary header. Structural errors raise `ValidationError` with all issues listed in `err.problems`.

## Rust API and measured write performance

In Rust, new files and copies go through `segyrs::write::NewFile`, `create`, and `copy`; streaming operations write through `FileSink`; and in-place edits use `segyrs::write::Editor`.

Measured on 2026-11-17 (Intel i9-13980HX, 32 threads, Micron 2400 NVMe, btrfs with zstd:3 on dm-crypt, load average 7 to 37, medians of 5 interleaved rounds including `fdatasync`, pseudo-random samples, `mise run bench-write`):

| Operation (300,000 traces x 1,500 samples, 1.87 GB) | Median | Throughput |
| --- | ---: | ---: |
| Single-thread baseline buffer write + `fdatasync` | 0.652 s | 2.87 GB/s |
| `copy`, IBM to IBM (raw bytes) | 0.725 s | 2.58 GB/s |
| `copy`, IBM to IEEE float32 | 0.739 s | 2.53 GB/s |
| `create` from `f32` array to IBM with two overlays | 1.070 s | 1.75 GB/s |

In-place single-column header update across 300,000 traces (stride 6,240 bytes, `examples/edit_bench`):

| Strategy | Warm | Cold |
| --- | ---: | ---: |
| Per-trace `pwrite` in file order | 2.494 s | 4.876 s |
| Multi-threaded `pwrite` | 2.777 s | 68.127 s |
| Shared `mmap` + `msync` | 3.469 s | 3.370 s |
| Read-patch-write contiguous runs (`Editor` default <= 16 KiB) | 0.802 s | 1.233 s |
