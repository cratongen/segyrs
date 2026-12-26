# Pre-stack gather conditioning, NMO stack, and SEG-Y hand-off

This case study runs a 2D marine pre-stack conditioning and stacking workflow end to end. You open a varying-fold CDP gather file, audit its offset and midpoint headers against source and receiver coordinates, filter out noisy far offsets, clip amplitude spikes while keeping the IBM format, regularize the gathers with a live-trace mask, apply normal moveout (NMO) with a stretch mute, verify signal-to-noise gain and reflector timing, and export a validated post-stack SEG-Y file plus a `__minetypes__` protocol round-trip.

The script [`examples/case_study_prestack_conditioning.py`](https://github.com/cratongen/segyrs/blob/main/examples/case_study_prestack_conditioning.py) runs every block on this page and asserts every check. Run it from a checkout with `mise run example`.

## Synthetic 2D marine line

The script generates 60 CDPs (2001 to 2060, 12.5 m spacing) with roll-on and roll-off fold building from 2 up to 16 offsets (150 m to 2400 m in 150 m steps). Each trace has 351 samples at 4 ms (0 to 1400 ms). Three structured reflectors sit at zero-offset times of 360, 660, and 940 ms with RMS velocities of 2000, 2300, and 2600 m/s. Gaussian noise of standard deviation 0.14 sits over the gathers, along with four far-offset swell spikes (`+18.0` at offsets >= 2250 m) and one mid-offset glitch (`-14.0` at CDP 2030, offset 1050 m).

## Step 1: Open and audit acquisition geometry

Point `inline_byte=21` at the CDP number because a 2D line stores no 3D inline or crossline keys. Check `offset` against `|group_x - source_x|` and `cdp_x` against `(source_x + group_x) / 2` before trusting the gathers.

```python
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
```

```text
<segyrs.Volume (trace: 848, time: 351)> float32 ibm_float32, lazy, chunks of whole traces
  trace      0 .. 847
  time       0 .. 1400000 us
  geometry   sparse
Geometry(kind='sparse', axes=(), inlines=60, crosslines=1, offsets=16, bytes=(inline=21, crossline=193, offset=37))
geometry audit: max offset error 0.00 m, max CDP midpoint error 0.00 m
segyrs section: whole volume | x trace (16 positions), y time (ms) (351 positions) | grid 16x351 | clip ±0.574 (p98 of drawn view) | grey
```

![Raw CDP 2030 gather: 16 offsets showing three hyperbolic events in background noise, plus a mid-offset amplitude glitch](img/prestack-raw-gather-cdp2030.png)

## Step 2: Offset filtering and streaming amplitude clip

Drop the three noisy outer offsets with `raw.filter(offset=(150, 1950))`. That predicate runs in Rust on the offset header column and returns a lazy `(trace, time)` volume without decoding samples. Next, clip remaining spikes to `[-2.5, 2.5]` with `clip`. The kernel streams traces straight to disk while keeping `ibm_float32`.

```python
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
```

```text
kept 708 of 848 traces after offset filter (150..1950 m)
clipped 1 samples; range [-2.500, 1.552], format ibm_float32
segyrs section: whole volume | x trace (13 positions), y time (ms) (351 positions) | grid 13x351 | clip ±0.577 (p98 of drawn view) | grey
```

![Conditioned CDP 2030 gather: 13 offsets from 150 m to 1950 m with the mid-offset spike clipped to -2.5](img/prestack-conditioned-gather-cdp2030.png)

## Step 3: Regularize with a live mask, apply NMO, and stack

Call `cond.to_regular(fill=0.0)` to materialize the varying-fold gathers as a 4D array `(60, 1, 13, 351)` together with a boolean `mask`. Always carry `mask` into stacking so padded zeros at roll-on and roll-off CDPs never dilute the stack.

Apply normal moveout using the RMS velocity profile and mute samples whose NMO stretch exceeds 40 percent. Divide the stacked sum only by `fold_t`, the count of live unmuted traces at each CDP and sample.

```python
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
```

```text
regularized grid: (60, 1, 13, 351), live traces 708, empty slots 72
```

## Step 4: Quantify SNR gain and reflector timing

Compare peak-to-noise-RMS ratio on the near trace at CDP 2030 against the stacked trace in a deep unmuted noise window (1080 to 1240 ms). With 13 live offsets, incoherent Gaussian noise drops by roughly `sqrt(13) = 3.61`. Then pick all three stacked horizons across the interior full-fold CDPs and confirm that every pick lies within one sample (4 ms) of the true zero-offset model time.

```python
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
```

```text
CDP 2030 SNR: single trace 7.62, NMO stack 27.94 (3.66x)
stacked horizon t0=360 ms: max pick error 3.27 ms
stacked horizon t0=660 ms: max pick error 3.15 ms
stacked horizon t0=940 ms: max pick error 3.15 ms
```

Stacking lifts the SNR from 7.62 to 27.94 (3.66x), matching the theoretical fold improvement, and all three reflectors stay within one sample of their model times.

## Step 5: Export post-stack SEG-Y and verify protocol hand-off

Write the conditioned 2D stack as `ieee_float32`, set the binary-header measurement system to metres with `segyrs.edit`, and validate the output with `segyrs.validate`. Finally, verify that `stacked_vol.__minetypes__()` produces a `seismic_volume` payload that round-trips bit for bit through `segyrs.create`.

```python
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
```

```text
validated stack: 60 traces x 351 samples, ieee_float32, unit=meters
protocol kind: seismic_volume  round-trip exact: True
segyrs section: crossline 1 | x inline (60 positions), y time (ms) (351 positions) | grid 60x351 | clip ±0.561 (p98 of drawn view) | grey
```

![Conditioned 2D NMO stack: three continuous structured reflectors near 360, 660, and 940 ms emerge cleanly below the shallow stretch-mute zone](img/prestack-nmo-stack.png)
