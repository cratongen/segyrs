"""Case study 1: 3D survey QC, horizon extraction, and Zarr v3 export.

Script behind docs/case-studies/survey-qc-and-zarr.md. Run with `mise run example`.
Writes temporary SEG-Y and Zarr outputs to a scratch directory deleted at exit, and
writes PNG figures to --figures (default: the scratch directory).
"""

from __future__ import annotations

import argparse
import atexit
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import segyrs

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--figures", type=Path, help="directory for the PNG figures")
args = parser.parse_args()
workdir = Path(tempfile.mkdtemp(prefix="segyrs-case1-"))
atexit.register(shutil.rmtree, workdir, ignore_errors=True)
figures = args.figures or workdir
figures.mkdir(parents=True, exist_ok=True)

# -- Build a realistic synthetic 3D post-stack delivery with known defects --
rng = np.random.default_rng(20261125)
inlines = np.arange(1000, 1064)
crosslines = np.arange(2000, 2080)
n_il, n_xl = len(inlines), len(crosslines)
n_samples, dt_us, delay_ms = 201, 4000, 200
t = delay_ms / 1000 + np.arange(n_samples) * dt_us / 1e6

il, xl = np.meshgrid(inlines, crosslines, indexing="ij")
u = (il - inlines[0]) / (inlines[-1] - inlines[0])
v = (xl - crosslines[0]) / (crosslines[-1] - crosslines[0])

# Target horizon with a sinuous bright-spot channel
channel_center = 2040.0 + 10.0 * np.sin(2.0 * np.pi * u)
in_channel = np.abs(xl - channel_center) <= 4.0
target_twt = 0.60 + 0.03 * u - 0.02 * v
target_rc = np.where(in_channel, -1.4, -0.35)

horizons = [
    (0.38 + 0.04 * u, np.full_like(u, 0.8)),
    (target_twt, target_rc),
    (0.82 + 0.03 * (il >= 1036), np.full_like(u, 0.6)),
]
reflectivity = np.zeros((n_il, n_xl, n_samples), dtype=np.float64)
for twt, rc in horizons:
    k = np.rint((twt - t[0]) * 1e6 / dt_us).astype(int)
    np.put_along_axis(reflectivity, k[..., None], rc[..., None], axis=-1)

tw = np.arange(-20, 21) * dt_us / 1e6
ricker = (1 - 2 * (np.pi * 25 * tw) ** 2) * np.exp(-((np.pi * 25 * tw) ** 2))
cube = np.apply_along_axis(np.convolve, -1, reflectivity, ricker, mode="same")
cube = (cube + 0.04 * rng.standard_normal(cube.shape)).astype(np.float32)

# Rotated survey coordinates in metres (25 m inline, 12.5 m crossline)
azimuth = np.deg2rad(25)
along_il = (il - inlines[0]) * 25.0
along_xl = (xl - crosslines[0]) * 12.5
cdp_x = np.round(480_000.0 + along_il * np.cos(azimuth) - along_xl * np.sin(azimuth), 2)
cdp_y = np.round(6_250_000.0 + along_il * np.sin(azimuth) + along_xl * np.cos(azimuth), 2)

# Inject delivery defects: 48 missing corner traces, 3 spike traces, shuffled order
missing_corner = (il < 1006) & (xl < 2008)
assert int(missing_corner.sum()) == 48
keep = (~missing_corner).ravel()
flat_il = il.ravel()[keep]
flat_xl = xl.ravel()[keep]
flat_x = cdp_x.ravel()[keep]
flat_y = cdp_y.ravel()[keep]
flat_traces = cube.reshape(-1, n_samples)[keep].copy()

spike_slots = [(1032, 2036), (1020, 2050), (1048, 2022)]
for bad_il, bad_xl in spike_slots:
    idx = int(np.flatnonzero((flat_il == bad_il) & (flat_xl == bad_xl))[0])
    flat_traces[idx, ::5] += rng.choice([-30.0, 30.0], size=len(flat_traces[idx, ::5]))

order = rng.permutation(len(flat_il))
raw_path = workdir / "delivery-raw.sgy"
segyrs.create(
    raw_path,
    flat_traces[order],
    sample_format="ibm_float32",
    sample_interval_us=dt_us,
    inline=flat_il[order],
    crossline=flat_xl[order],
    headers={"cdp_x": flat_x[order], "cdp_y": flat_y[order], "scalco": -100, "delay": delay_ms},
    text=[
        "C 1 SYNTHETIC 3D SURVEY DELIVERY, SEED 20261125. NOT FIELD DATA.",
        "C 2 INLINE BYTE 189, CROSSLINE BYTE 193, CDP X/Y BYTES 181/185 (METRES).",
        "C 3 SCALCO -100, SAMPLE INTERVAL 4 MS, DELAY 200 MS, IBM FLOAT32.",
    ],
)

# -- Step 1: Validate and open with an index sidecar --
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

# -- Step 2: Streaming QC and in-place trace kill --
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

# Resort first so we can draw the before-QC inline section on a grid
sorted_before = workdir / "sorted-before-qc.sgy"
vol.resort(sorted_before, by=["inline", "crossline"])
regular_before = workdir / "regular-before-qc.sgy"
segyrs.open(sorted_before).to_regular(regular_before)
pic_before = (
    segyrs.open(regular_before, dead_trace="trace_id").sel(inline=1032).plot(width=640, height=400)
)
pic_before.save(figures / "qc-inline-1032-before.png")
print(pic_before.text)

# Kill the 3 spike traces in place, mark trace_id=2, set measurement_system=1 (meters)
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

# -- Step 3: Resort and regularize onto a complete 3D grid --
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

# -- Step 4: Crop target subvolume and extract horizon amplitude anomaly --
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

# -- Step 5: Export target subvolume to Zarr v3 and verify metadata and chunks --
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
