# Cloud and Zarr

Object-store reads (`segyrs.open` on URLs) and Zarr v3 export (`Volume.to_zarr`) are built into the standard `segyrs` wheel via the `segyrs-interop` Rust crate (`cloud` and `zarr` features). Both APIs are experimental and require no extra Python packages.

## Read from object storage

Pass an `s3://`, `s3a://`, `gs://`, `az://`, `abfs://`, `abfss://`, `http(s)://`, or `file://` URL to `segyrs.open`. Plain local paths (including Windows drive paths such as `C:\...` and `pathlib.Path`) stay on the local memory-mapped path.

<!-- doc-block: no-run, needs an object store and its credentials -->
```python
import segyrs

vol = segyrs.open("s3://bucket/survey.sgy", storage_options={"aws_region": "eu-west-1"})
section = vol.sel(crossline=2030).numpy()
summary = vol.to_zarr("s3://bucket/survey.zarr", storage_options={"aws_region": "eu-west-1"})
```

You can test the exact same object-store reader locally with a `file://` URL:

```python
from pathlib import Path
import segyrs

url = Path("survey.sgy").resolve().as_uri()
vol = segyrs.open(url)
section = vol.sel(crossline=2030).numpy()
summary = vol.to_zarr("survey.zarr")
assert summary["chunks_missing"] == 0
```

### Storage and cache options

`storage_options` accepts a single mapping holding both store credentials/endpoints and read-cache settings. Values may be strings, numbers, or booleans. Credentials also load from standard environment variables (`AWS_*`, `GOOGLE_*`, `AZURE_*`). Passing an unknown key raises `SegyrsError` so mistyped credentials never fail silently. Passing `storage_options` on a local filesystem path raises `ValueError`. Plain `http://` servers require `storage_options={"allow_http": True}` and must support `HEAD` and ranged `GET` requests.

| Reader cache key | Default | Purpose |
| --- | --- | --- |
| `block_size` | 4 MiB | Alignment size of cache fills and split size for long requests. |
| `readahead` | 8 | Number of blocks prefetched ahead of sequential reads. |
| `coalesce_gap` | 1 MiB | Maximum byte gap merged during selection prefetching. |
| `concurrency` | 32 | Maximum concurrent HTTP range requests per reader. |
| `cache_bytes` | 25% of available RAM | LRU block cache budget. |
| `request_timeout` | 60 s | Per-attempt deadline before retrying. |
| `retries` | 3 | Retry attempts after a timeout or transient error. |

### Range coalescing and concurrency

Because SEG-Y selections (such as crosslines) touch many non-contiguous trace ranges, `Volume.numpy()` prefetches all byte ranges required by the selection in coalesced parallel requests before decoding. Select all needed traces and call `.numpy()` once rather than looping per trace.

All network I/O runs on a shared Tokio runtime (`segyrs-io` threads) with the GIL released. Opening a remote URL always performs a full header scan (`scan="full"`), which touches most pages of a typical file once via large parallel range requests.

## Export to Zarr v3

Call `vol.to_zarr(dest, *, chunks=None, target_chunk_bytes=None, storage_options=None)` on the root `Volume` returned by `segyrs.open` to write a Zarr v3 group locally or to an object store URL. Selections cannot be exported directly; crop with `to_segy` first if you only want a subvolume. When writing to a URL, pass only store keys in `storage_options` (reader cache keys raise `SegyrsError`).

`to_zarr` returns a summary dict with keys `dims`, `shape`, `chunks`, `data_type`, `chunks_written`, and `chunks_missing`.

### Zarr group layout

The exported root `zarr.json` records `segy_sample_format`, `segy_revision`, `sample_interval_us`, `geometry`, `n_traces`, `segyrs_version`, and the first textual header block. The group contains:

| Array | Dimensions | Dtype and meaning |
| --- | --- | --- |
| `data` | `(inline, crossline[, offset], time)` or `(trace, time)` | Decoded sample dtype (`float32` for IBM, integer formats preserved). |
| `trace_mask` | Grid trace dims | `bool`, `True` where a trace exists. |
| `inline`, `crossline`, `offset`, or `trace` | 1D coordinate | `int64` axis labels in on-disk order. |
| `time` or `depth` | 1D coordinate | `float64` vertical axis (`depth` when opened with `depth=True`). |
| `cdp_x`, `cdp_y` | Grid trace dims | `float64` coordinates with `scalco` applied. |

Files receive grid dimensions when every trace occupies a unique `(inline, crossline, offset)` cell and the bounding box holds at most twice the trace count; otherwise they export as `(trace, time)`.

### Chunking and missing chunks

By default, chunks hold whole traces grouped along the fastest on-disk axis up to `target_chunk_bytes` (8 MiB). Pass `chunks=[...]` with one integer per dimension to rechunk explicitly, including along time.

Empty chunks (containing no live traces) are not written to storage. Zarr v3 returns the fill value (`0`, and `False` in `trace_mask`) for missing chunks without raising `KeyError`. `segyrs` writes raw little-endian chunks with the `bytes` codec, regular chunk grid, `/` chunk separator, no compressor, and no `_FillValue` or `scale_factor` attributes so readers never rewrite real zero amplitudes as NaN.
