"""Case study 2: Pre-stack gather conditioning, NMO stack, and SEG-Y hand-off.

Script behind docs/case-studies/prestack-conditioning.md. Run with `mise run example`.
Writes temporary SEG-Y files to a scratch directory deleted at exit, and writes PNG
figures to --figures (default: the scratch directory).
"""

from __future__ import annotations

import argparse
import atexit
import shutil
import tempfile
from pathlib import Path

import numpy as np

import segyrs

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--figures", type=Path, help="directory for the PNG figures")
args = parser.parse_args()
workdir = Path(tempfile.mkdtemp(prefix="segyrs-case2-"))
atexit.register(shutil.rmtree, workdir, ignore_errors=True)
figures = args.figures or workdir
figures.mkdir(parents=True, exist_ok=True)

# -- Build a synthetic 2D pre-stack marine line with varying fold and noise --
rng = np.random.default_rng(20261126)
cdps = np.arange(2001, 2061)
nominal_offsets = np.arange(150, 2550, 150)  # 16 offsets: 150..2400 m
n_samples, dt_us = 351, 4000
t_s = np.arange(n_samples) * dt_us / 1e6

# Roll-on and roll-off fold (2, 4, ..., 16, ..., 4, 2)
fold = np.minimum(len(nominal_offsets), 2 + 2 * np.minimum(cdps - cdps[0], cdps[-1] - cdps))
cdp_col = np.repeat(cdps, fold)
offset_col = np.concatenate([nominal_offsets[:n] for n in fold])

# Acquisition coordinates along a straight east-west line (12.5 m CDP spacing)
cdp_x = 320_000.0 + (cdp_col - cdps[0]) * 12.5
source_x = cdp_x - offset_col / 2.0
group_x = cdp_x + offset_col / 2.0

# Three structured reflectors with hyperbolic moveout from a depth-varying RMS velocity
events = [(0.36, 1.0), (0.66, -0.8), (0.94, 0.7)]
v_knots_t = np.array([0.36, 0.66, 0.94])
v_knots_val = np.array([2000.0, 2300.0, 2600.0])
structure = 0.04 * np.sin((cdps - cdps[0]) / (cdps[-1] - cdps[0]) * np.pi)
tw = np.arange(-20, 21) * dt_us / 1e6
ricker = (1 - 2 * (np.pi * 25 * tw) ** 2) * np.exp(-((np.pi * 25 * tw) ** 2))

reflectivity = np.zeros((len(cdp_col), n_samples), dtype=np.float64)
shifts = structure[cdp_col - cdps[0]]
for t0, rc in events:
    t0_local = t0 + shifts
    v_local = np.interp(t0_local, v_knots_t, v_knots_val)
    twt = np.sqrt(t0_local**2 + (offset_col / v_local) ** 2)
    k = np.rint(twt * 1e6 / dt_us).astype(int)
    hit = np.flatnonzero((k >= 0) & (k < n_samples))
    reflectivity[hit, k[hit]] = rc

noise_std = 0.14
raw_traces = np.apply_along_axis(np.convolve, -1, reflectivity, ricker, mode="same")
raw_traces = (raw_traces + noise_std * rng.standard_normal(raw_traces.shape)).astype(np.float32)

# Inject realistic noise bursts: far-offset swell spikes and mid-offset glitches
far_hits = np.flatnonzero(offset_col >= 2250)[:4]
raw_traces[far_hits, 40:50] += 18.0
mid_hit = int(np.flatnonzero((cdp_col == 2030) & (offset_col == 1050))[0])
raw_traces[mid_hit, 120] = -14.0

raw_path = workdir / "marine-prestack.sgy"
segyrs.create(
    raw_path,
    raw_traces,
    sample_format="ibm_float32",
    sample_interval_us=dt_us,
    headers={
        "cdp": cdp_col,
        "offset": offset_col,
        "cdp_x": cdp_x,
        "cdp_y": 6_800_000.0,
        "source_x": source_x,
        "source_y": 6_800_000.0,
        "group_x": group_x,
        "group_y": 6_800_000.0,
        "scalco": -100,
    },
    text=[
        "C 1 SYNTHETIC 2D MARINE PRE-STACK LINE, SEED 20261126. NOT FIELD DATA.",
        "C 2 CDP BYTE 21, OFFSET BYTE 37 (METRES), CDP SPACING 12.5 M.",
        "C 3 COORDINATES IN METRES, SCALCO -100, IBM FLOAT32, 4 MS.",
    ],
)

# -- Step 1: Open and audit acquisition geometry --
raw = segyrs.open(raw_path, inline_byte=21)
print(raw)
print(raw.geometry)
assert raw.geometry.kind == "sparse"
assert raw.shape == (len(cdp_col), n_samples)

coord_offset = np.abs(raw.coords["group_x"] - raw.coords["source_x"])
midpoint = 0.5 * (raw.coords["source_x"] + raw.coords["group_x"])
offset_err = float(np.abs(coord_offset - raw.coords["offset"]).max())
cdp_err = float(np.abs(midpoint - raw.coords["cdp_x"]).max())
print(
    f"geometry audit: max offset error {offset_err:.2f} m, max CDP midpoint error {cdp_err:.2f} m"
)
assert offset_err == 0.0 and cdp_err == 0.0

pic_raw = raw.sel(inline=2030).plot(width=520, height=400)
pic_raw.save(figures / "prestack-raw-gather-cdp2030.png")
print(pic_raw.text)

# -- Step 2: Offset filtering and streaming amplitude clip --
usable = raw.filter(offset=(150, 1950))
clipped_path = workdir / "marine-conditioned.sgy"
changed = usable.clip(-2.5, 2.5, clipped_path)
cond = segyrs.open(clipped_path, inline_byte=21)
cond_stats = cond.stats()
print(f"kept {cond.shape[0]} of {raw.shape[0]} traces after offset filter (150..1950 m)")
print(
    f"clipped {changed} samples; range [{cond_stats['min']:.3f}, {cond_stats['max']:.3f}],"
    f" format {cond.attrs['sample_format']}"
)
assert cond.shape[0] < raw.shape[0]
assert changed >= 1
assert cond.attrs["sample_format"] == "ibm_float32"
assert cond_stats["min"] >= -2.5 and cond_stats["max"] <= 2.5

pic_cond = cond.sel(inline=2030).plot(width=520, height=400)
pic_cond.save(figures / "prestack-conditioned-gather-cdp2030.png")
print(pic_cond.text)

# -- Step 3: Regularize with live mask, apply NMO with stretch mute, and stack --
dense, mask, coords = cond.to_regular(fill=0.0)
print(
    f"regularized grid: {dense.shape}, live traces {int(mask.sum())},"
    f" empty slots {int((~mask).sum())}"
)
assert dense.shape == (len(cdps), 1, 13, n_samples)
assert int(mask.sum()) == cond.shape[0]

# Velocity model interpolated along zero-offset time
v_t0 = np.interp(t_s, v_knots_t, v_knots_val)

gathers = dense[:, 0, :, :]  # (n_cdp, n_off, n_samples)
live = mask[:, 0, :]  # (n_cdp, n_off)
offs = coords["offset"].astype(np.float64)

# Vectorized NMO correction with 40% stretch mute
t_nmo = np.sqrt(t_s[None, :] ** 2 + (offs[:, None] / v_t0[None, :]) ** 2)
stretch = np.where(t_s[None, :] > 0, (t_nmo - t_s[None, :]) / np.maximum(t_s[None, :], 1e-6), 1.0)
unmuted = (t_nmo <= t_s[-1]) & (stretch <= 0.40)

nmo_cube = np.zeros_like(gathers)
for i in range(len(cdps)):
    for j in range(len(offs)):
        if not live[i, j]:
            continue
        interp = np.interp(t_nmo[j], t_s, gathers[i, j], left=0.0, right=0.0)
        nmo_cube[i, j] = np.where(unmuted[j], interp, 0.0)

# Stack strictly over live, unmuted traces
weight = live[:, :, None] & unmuted[None, :, :]
fold_t = weight.sum(axis=1)
stack = np.divide(
    nmo_cube.sum(axis=1),
    fold_t,
    out=np.zeros((len(cdps), n_samples), dtype=np.float32),
    where=fold_t > 0,
)

# -- Step 4: Quantitative SNR improvement and reflector timing checks --
mid_idx = int(np.flatnonzero(cdps == 2030)[0])
noise_window = (t_s >= 1.08) & (t_s <= 1.24)
single_trace = gathers[mid_idx, 0]
single_snr = float(np.abs(single_trace).max() / np.std(single_trace[noise_window]))
stack_snr = float(np.abs(stack[mid_idx]).max() / np.std(stack[mid_idx, noise_window]))
snr_gain = stack_snr / single_snr
print(f"CDP 2030 SNR: single trace {single_snr:.2f}, NMO stack {stack_snr:.2f} ({snr_gain:.2f}x)")
assert snr_gain > 2.5

# Check reflector arrival times on the stack across the interior full-fold CDPs
for t0, _ in events:
    errors_ms = []
    for i in range(6, len(cdps) - 6):
        expected_s = t0 + structure[i]
        centre = round(expected_s * 1e6 / dt_us)
        lo, hi = max(centre - 5, 0), min(centre + 6, n_samples)
        picked_s = (lo + int(np.argmax(np.abs(stack[i, lo:hi])))) * dt_us / 1e6
        errors_ms.append(abs(picked_s - expected_s) * 1000.0)
    worst_ms = max(errors_ms)
    print(f"stacked horizon t0={t0 * 1000:.0f} ms: max pick error {worst_ms:.2f} ms")
    assert worst_ms <= dt_us / 1000.0

# -- Step 5: Export stacked 2D line and verify __minetypes__ protocol hand-off --
stack_path = workdir / "marine-stack.sgy"
segyrs.create(
    stack_path,
    stack[:, None, :],
    sample_format="ieee_float32",
    sample_interval_us=dt_us,
    inline=cdps,
    crossline=[1],
    headers={
        "cdp": cdps,
        "cdp_x": 320_000.0 + (cdps - cdps[0]) * 12.5,
        "cdp_y": 6_800_000.0,
        "scalco": -100,
    },
    text=[
        "C 1 CONDITIONED 2D NMO STACK, SEED 20261126. NOT FIELD DATA.",
        "C 2 OFFSET FILTER 150-1950 M, CLIP [-2.5, 2.5], 40% STRETCH MUTE.",
        "C 3 CDP IN BYTES 21-24 AND 189-192, IEEE FLOAT32, 4 MS.",
    ],
)
binary = bytearray(segyrs.open(stack_path).binary_header_bytes)
binary[54:56] = (1).to_bytes(2, "big")
with segyrs.edit(stack_path) as ed:
    ed.write_binary_header(bytes(binary))

stacked_vol = segyrs.open(stack_path)
stack_layout = segyrs.validate(stack_path)
print(
    f"validated stack: {stack_layout['n_traces']} traces x {stack_layout['n_samples']} samples,"
    f" {stack_layout['sample_format']}, unit={stacked_vol.attrs['measurement_system']}"
)
assert stack_layout["n_traces"] == len(cdps)
assert stacked_vol.attrs["measurement_system"] == "meters"

# Protocol round-trip check (__minetypes__)
payload = stacked_vol.__minetypes__()
proto_path = workdir / "marine-stack-protocol.sgy"
segyrs.create(proto_path, payload, sample_format="ieee_float32")
proto_vol = segyrs.open(proto_path)
exact = bool(np.array_equal(proto_vol.numpy(), stacked_vol.numpy()))
print("protocol kind:", payload["kind"], " round-trip exact:", exact)
assert payload["kind"] == "seismic_volume"
assert np.array_equal(proto_vol.numpy(), stacked_vol.numpy())

pic_stack = stacked_vol.sel(crossline=1).plot(width=640, height=400)
pic_stack.save(figures / "prestack-nmo-stack.png")
print(pic_stack.text)
