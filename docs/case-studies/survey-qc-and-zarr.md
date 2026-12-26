# 3D survey QC, horizon extraction, and Zarr v3 export

This case study walks through a complete post-stack 3D delivery workflow. You receive an unsorted SEG-Y volume with missing corner traces, three corrupted spike traces, and a missing length unit in its binary header. You validate the file, open it with an index sidecar, isolate the corrupted traces without harming a reservoir bright spot, patch the file in place, regularize the survey onto a complete 3D grid, crop a target subvolume, quantify a channel anomaly along a horizon, and export the result to Zarr v3.

The script [`examples/case_study_3d_survey_qc_zarr.py`](https://github.com/cratongen/segyrs/blob/main/examples/case_study_3d_survey_qc_zarr.py) runs every block on this page and asserts every quantitative check. Run it from a checkout with `mise run example`.

## Survey setup and delivery defects

The script builds a 64 by 80 inline-crossline cube of 201 samples at 4 ms, starting at a 200 ms recording delay. Three reflectors define the model: a shallow dipping marker near 380 ms, a target sandstone horizon near 600 ms containing a sinuous bright-spot channel (reflection coefficient -1.4 against a -0.35 background), and a faulted basement reflector near 820 ms. Map coordinates (`cdp_x`, `cdp_y`) sit on a 25 degree rotated grid with 25 m inline spacing and 12.5 m crossline spacing, stored as centimetres with `scalco = -100`.

Four realistic delivery problems go into `delivery-raw.sgy`: 48 traces are dropped from one corner, three traces receive `+-30` amplitude spikes on every fifth sample, all remaining traces are written in shuffled order, and the binary header leaves `measurement_system` set to 0.

## Step 1: Validate and open with an index cache

Run `segyrs.validate` first to confirm the file structure before opening it. Pass `index_cache` to `segyrs.open` when you expect to reopen an irregular file. The first open scans every trace header and writes a sidecar index; the second open reloads that sidecar directly and still reads zero sample bytes.

```python
layout = segyrs.validate(raw_path)
print(
    f"validated: {layout['n_traces']} traces x {layout['n_samples']} samples,"
    f" {layout['sample_format']}, {layout['sample_interval_us']} us"
)
assert layout["n_traces"] == n_il * n_xl - 48

cache_dir = workdir / "index-cache"
vol = segyrs.open(raw_path, index_cache=cache_dir)
vol_cached = segyrs.open(raw_path, index_cache=cache_dir)
print("geometry:", vol.geometry)
print("first open source:", vol.geometry.source, " second open source:", vol_cached.geometry.source)
assert vol.traces_read == 0
assert vol.geometry.kind == "sparse"
assert len(vol.geometry.missing_pairs) == 48
assert not np.all(np.diff(vol.headers["inline"]) >= 0)
assert vol.geometry.source == "scan"
assert vol_cached.geometry.source == "index_cache"
```

```text
validated: 5072 traces x 201 samples, ibm_float32, 4000 us
geometry: Geometry(kind='sparse', axes=(), inlines=64, crosslines=80, offsets=1, missing_pairs=48, bytes=(inline=189, crossline=193, offset=37))
first open source: scan  second open source: index_cache
```

Because 48 corner positions have no trace and the remaining 5072 traces are shuffled, `vol.geometry.kind` reports `sparse` with `missing_pairs=48`.

## Step 2: Streaming QC and in-place trace kill

Compute global amplitude statistics with `vol.stats()` and per-trace RMS values with `vol.rms()`. Both kernels stream in Rust across all cores without loading the cube into Python.

A tight statistical outlier cutoff can misclassify genuine geological bright spots as bad traces. In this cube, channel traces sit near 1.6 times the background RMS, while the three corrupted traces exceed 5 times the median RMS. Using `5.0 * median_rms` isolates the three spike traces and preserves the channel.

```python
raw_stats = vol.stats()
trace_rms = vol.rms()
median_rms = float(np.median(trace_rms))
bad_traces = np.flatnonzero(trace_rms > 5.0 * median_rms)
bad_keys = sorted(
    zip(vol.headers["inline"][bad_traces], vol.headers["crossline"][bad_traces], strict=True)
)
print(f"raw max |amp|: {max(abs(raw_stats['min']), abs(raw_stats['max'])):.2f}")
print(f"median trace RMS: {median_rms:.4f}, threshold (5x): {5.0 * median_rms:.4f}")
print(f"flagged spike traces ({len(bad_traces)}):", [(int(a), int(b)) for a, b in bad_keys])
assert [(int(a), int(b)) for a, b in bad_keys] == sorted(spike_slots)
```

```text
raw max |amp|: 31.04
median trace RMS: 0.1357, threshold (5x): 0.6786
flagged spike traces (3): [(1020, 2050), (1032, 2036), (1048, 2022)]
```

Inline 1032 before QC shows the corrupted trace at crossline 2036 running vertically through the section beside the bright-spot channel.

![Inline 1032 before QC: a spiked trace at crossline 2036 runs vertically beside the bright-spot channel near 600 ms](img/qc-inline-1032-before.png)

Fix the delivery in place with `segyrs.edit` rather than rewriting the raw file. Set `trace_id = 2` on the three corrupted traces, zero their samples, set binary-header bytes 3255-3256 to `1` (metres), and document the edit on card 5 of the textual header.

```python
trace_id = np.ones(layout["n_traces"], dtype=np.int16)
trace_id[bad_traces] = 2
binary = bytearray(vol.binary_header_bytes)
binary[54:56] = (1).to_bytes(2, "big")
cards = bytearray(vol.textual_header_bytes[0])
cards[320:400] = "C 5 QC: 3 SPIKE TRACES KILLED (TRACE_ID=2), MEASUREMENT SYSTEM=METERS.".ljust(
    80
).encode("cp037")

with segyrs.edit(raw_path) as ed:
    ed.write_textual_block(0, bytes(cards))
    ed.write_binary_header(bytes(binary))
    ed.set_header("trace_id", trace_id)
    for tr in bad_traces:
        ed.write_traces(np.zeros(n_samples, np.float32), first=int(tr))

qc_vol = segyrs.open(raw_path, dead_trace="trace_id")
qc_stats = qc_vol.stats()
print(
    f"post-QC max |amp|: {max(abs(qc_stats['min']), abs(qc_stats['max'])):.3f},"
    f" dead traces: {int((~qc_vol.coords['trace_mask']).sum())},"
    f" unit: {qc_vol.attrs['measurement_system']}"
)
assert max(abs(qc_stats["min"]), abs(qc_stats["max"])) < 2.5
assert int((~qc_vol.coords["trace_mask"]).sum()) == 3
assert qc_vol.attrs["measurement_system"] == "meters"
```

```text
post-QC max |amp|: 1.515, dead traces: 3, unit: meters
```

## Step 3: Resort and regularize to a complete 3D grid

Sort the traces by `["inline", "crossline"]` with `resort`, then stream the sparse grid to a dense SEG-Y file with `to_regular`. Empty corner slots are written as dead traces (`trace_id = 2`) with affine-interpolated CDP coordinates. Opening the regularized file with `dead_trace="trace_id"` produces a complete `inline_major` 3D grid carrying 51 dead traces in total (48 padded corners plus 3 killed spike traces).

```python
sorted_path = workdir / "survey-sorted.sgy"
resort_report = qc_vol.resort(sorted_path, by=["inline", "crossline"])
sorted_vol = segyrs.open(sorted_path, dead_trace="trace_id")
print("resort:", resort_report)
print("sorted geometry:", sorted_vol.geometry)
assert sorted_vol.geometry.kind == "sparse"
assert len(sorted_vol.geometry.missing_pairs) == 48

regular_path = workdir / "survey-regular.sgy"
reg_summary = sorted_vol.to_regular(regular_path)
reg_vol = segyrs.open(regular_path, dead_trace="trace_id")
total_dead = int((~reg_vol.coords["trace_mask"]).sum())
print("regularized:", reg_summary, " shape:", reg_vol.shape, " total dead:", total_dead)
assert reg_summary == {"cells": n_il * n_xl, "filled": 48}
assert reg_vol.geometry.kind == "inline_major"
assert reg_vol.shape == (n_il, n_xl, n_samples)
assert total_dead == 48 + 3

# Verify coordinate bin spacing from scaled CDP coordinates
x_grid, y_grid = reg_vol.coords["cdp_x"], reg_vol.coords["cdp_y"]
il_step = float(np.hypot(x_grid[10, 10] - x_grid[9, 10], y_grid[10, 10] - y_grid[9, 10]))
xl_step = float(np.hypot(x_grid[10, 11] - x_grid[10, 10], y_grid[10, 11] - y_grid[10, 10]))
print(f"bin spacing: inline {il_step:.2f} m, crossline {xl_step:.2f} m")
assert abs(il_step - 25.0) < 0.02 and abs(xl_step - 12.5) < 0.02

pic_after = reg_vol.sel(inline=1032).plot(width=640, height=400)
pic_after.save(figures / "qc-inline-1032-after.png")
print(pic_after.text)
```

```text
resort: {'already_sorted': False, 'strategy': 'memory', 'runs': 0, 'spilled_bytes': 0}
sorted geometry: Geometry(kind='sparse', axes=(), inlines=64, crosslines=80, offsets=1, missing_pairs=48, bytes=(inline=189, crossline=193, offset=37))
regularized: {'cells': 5120, 'filled': 48}  shape: (64, 80, 201)  total dead: 51
bin spacing: inline 25.00 m, crossline 12.50 m
segyrs section: inline 1032 | x crossline (80 positions), y time (ms) (201 positions) | grid 80x201 | clip ±0.54 (p98 of drawn view) | grey
```

Inline 1032 now hatches the dead trace at crossline 2036 and excludes it from the display clip percentile.

![Inline 1032 after QC: crossline 2036 is hatched as a dead trace while the bright-spot channel next to it stays intact](img/qc-inline-1032-after.png)

## Step 4: Crop target subvolume and measure the horizon anomaly

Crop the reservoir interval (inlines 1008 to 1055, crosslines 2010 to 2069, time 440 to 760 ms) to a smaller SEG-Y file with `to_segy`. The writer preserves `ibm_float32` bit for bit and shifts the trace recording delay to 440 ms so every sample keeps its two-way time.

Extract a +-12 ms window (`above=3`, `below=3`) along the target horizon with `slice_horizon`, then compare mean windowed RMS inside the channel against the surrounding background using `trace_mask` to exclude dead traces.

```python
subvol_path = workdir / "target-subvolume.sgy"
reg_vol.sel(
    inline=slice(1008, 1055),
    crossline=slice(2010, 2069),
    time=slice(440_000, 760_000),
).to_segy(subvol_path)

subvol = segyrs.open(subvol_path, dead_trace="trace_id")
print("subvolume:", subvol)
assert subvol.shape == (48, 60, 81)
assert subvol.coords["time"][0] == 440_000
assert subvol.coords["time"][-1] == 760_000
assert subvol.attrs["sample_format"] == "ibm_float32"
assert segyrs.validate(subvol_path)["n_traces"] == 48 * 60

# Extract +-12 ms (above=3, below=3) around the target horizon
sub_horizon_us = target_twt[8:56, 10:70] * 1e6
win, valid = subvol.slice_horizon(sub_horizon_us, above=3, below=3)
assert valid.all()
win_rms = np.sqrt(np.mean(win.astype(np.float64) ** 2, axis=-1))
live_sub = subvol.coords["trace_mask"]
chan_mask = in_channel[8:56, 10:70] & live_sub
bg_mask = (~in_channel[8:56, 10:70]) & live_sub
chan_rms = float(win_rms[chan_mask].mean())
bg_rms = float(win_rms[bg_mask].mean())
ratio = chan_rms / bg_rms
print(f"horizon window RMS: channel {chan_rms:.3f}, background {bg_rms:.3f}, ratio {ratio:.2f}x")
assert ratio > 2.5

pic_slice = subvol.sel(time=600_000).plot(width=640, height=400)
pic_slice.save(figures / "qc-time-600ms-channel.png")
print(pic_slice.text)
```

```text
subvolume: <segyrs.Volume (inline: 48, crossline: 60, time: 81)> float32 ibm_float32, lazy, chunks of whole traces
  inline     1008 .. 1055
  crossline  2010 .. 2069
  time       440000 .. 760000 us
  geometry   inline_major
horizon window RMS: channel 0.804, background 0.204, ratio 3.94x
segyrs section: time (ms) 600 | x inline (48 positions), y crossline (60 positions) | grid 48x60 | clip ±1.066 (p98 of drawn view) | grey
```

The horizon window RMS inside the channel is 3.94 times the background. On the 600 ms time slice, the sinuous channel crosses the subvolume while the three killed traces appear as hatched cells.

![Time slice at 600 ms across the target subvolume: a sinuous dark-to-bright channel anomaly crosses the grid, with the three killed traces hatched](img/qc-time-600ms-channel.png)

## Step 5: Export to Zarr v3 and verify chunks

Export the cropped subvolume to a Zarr v3 group with explicit chunk shape `[16, 20, 81]`. Verify the written `zarr.json` metadata and read raw little-endian float32 chunk `data/c/0/0/0` straight from disk to prove bit-for-bit agreement with `subvol`.

```python
zarr_path = workdir / "target-subvolume.zarr"
zarr_summary = subvol.to_zarr(zarr_path, chunks=[16, 20, 81])
print("zarr export:", zarr_summary)
assert zarr_summary["dims"] == ["inline", "crossline", "time"]
assert zarr_summary["shape"] == [48, 60, 81]
assert zarr_summary["chunks"] == [16, 20, 81]
assert zarr_summary["data_type"] == "float32"
assert zarr_summary["chunks_written"] == 9
assert zarr_summary["chunks_missing"] == 0

group_meta = json.loads((zarr_path / "zarr.json").read_text(encoding="utf-8"))
data_meta = json.loads((zarr_path / "data" / "zarr.json").read_text(encoding="utf-8"))
fmt = group_meta["attributes"]["segy_sample_format"]
cshape = data_meta["chunk_grid"]["configuration"]["chunk_shape"]
print(
    f"zarr v{group_meta['zarr_format']}: segy_sample_format={fmt},"
    f" data_type={data_meta['data_type']}, chunk_shape={cshape}"
)
assert group_meta["zarr_format"] == 3
assert group_meta["attributes"]["segy_sample_format"] == "ibm_float32"

chunk0 = np.frombuffer(
    (zarr_path / "data" / "c" / "0" / "0" / "0").read_bytes(), dtype="<f4"
).reshape(16, 20, 81)
expected_chunk0 = subvol.isel(inline=slice(0, 16), crossline=slice(0, 20)).numpy()
assert np.array_equal(chunk0, expected_chunk0)
print("chunk c/0/0/0 matches subvolume bit for bit:", bool(np.array_equal(chunk0, expected_chunk0)))
```

```text
zarr export: {'dims': ['inline', 'crossline', 'time'], 'shape': [48, 60, 81], 'chunks': [16, 20, 81], 'data_type': 'float32', 'chunks_written': 9, 'chunks_missing': 0}
zarr v3: segy_sample_format=ibm_float32, data_type=float32, chunk_shape=[16, 20, 81]
chunk c/0/0/0 matches subvolume bit for bit: True
```

All 9 chunks are written with zero missing chunks, `segy_sample_format` records the original IBM encoding, and the first raw chunk matches the decoded subvolume bit for bit.
