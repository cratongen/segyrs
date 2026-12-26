---
title: segyrs
---

<div class="sg-hero" markdown>

![segyrs](brand/wordmark-black.svg#only-light){ width="372" }
![segyrs](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="sg-pitch">Read, write, edit, and stream large SEG-Y seismic files from Python on a parallel Rust core.</p>

[Install](install.md){ .md-button .md-button--primary }
[Guide](user-guide.md){ .md-button }
[Case studies](case-studies/survey-qc-and-zarr.md){ .md-button }
[GitHub](https://github.com/cratongen/segyrs){ .md-button }

</div>

`segyrs` handles SEG-Y rev 0, rev 1, rev 2.0, and rev 2.1 files with NumPy as its only Python runtime dependency. Opening a file reads headers without decoding samples. Selections, header column scans, writes, in-place edits, and whole-volume kernels run in Rust across every core with the GIL released. You can also render seismic sections directly to PNG in Jupyter without matplotlib, read from object storage, and export Zarr v3 groups.

`segyrs` 0.1.0 is alpha software, so minor versions may adjust the API. Installing from PyPI (`pip install segyrs`) includes the core reader, writer, in-place editor, streaming operations, built-in section renderer, and experimental object-store and Zarr v3 support. The experimental native viewer window (`segyrs.view`) builds from a repository checkout; see [Install](install.md).

## Quick start

```bash
pip install segyrs
```

If you do not have a SEG-Y file ready, create a small 50 by 60 by 200 synthetic cube. Every guide page in this documentation reuses `survey.sgy`:

<!-- doc-block: setup -->
```python
import numpy as np
import segyrs

cube = np.random.default_rng(0).standard_normal((50, 60, 200)).astype(np.float32)
segyrs.create("survey.sgy", cube, sample_format="ibm_float32", sample_interval_us=4000,
              inline=np.arange(1000, 1050), crossline=np.arange(2000, 2060))
```

Open the file lazily, decode one inline into a NumPy array, and save a rendered PNG section:

```python
vol = segyrs.open("survey.sgy")           # reads headers, not samples
section = vol.sel(inline=1020).numpy()    # reads one inline's traces
vol.sel(inline=1020).plot().save("il1020.png")
```

## Documentation map

| Section | What you find |
| --- | --- |
| [Install](install.md) | Wheels for Linux, macOS, and Windows, source builds, native viewer setup, and agent plugin installation. |
| [Guide](user-guide.md) | Reading and geometry, writing and in-place editing, streaming operations, sample formats, cloud and Zarr, and viewer plus benchmarks. |
| [Examples](examples/explore-3d-volume.md) | Focused runnable scripts covering 3D post-stack volumes, pre-stack gathers and 2D lines, and writing and editing. |
| [Case studies](case-studies/survey-qc-and-zarr.md) | End-to-end seismic workflows: 3D survey QC with Zarr v3 export, and 2D pre-stack gather conditioning with NMO stacking. |
| [API](api/index.md) | Auto-generated reference for `segyrs.open`, `Volume`, `Geometry`, `create`, `edit`, `validate`, `concat`, `Picture`, `view`, and exceptions. |

## License

Copyright 2026 the segyrs authors. `segyrs` is licensed under Apache-2.0 ([LICENSE](https://github.com/cratongen/segyrs/blob/main/LICENSE)). Distributed wheels include `THIRD-PARTY-LICENSES.txt` covering linked Rust crates. Test fixtures under `test-data/` carry their own licenses and are excluded from packages; see [test-data/LICENSE.md](https://github.com/cratongen/segyrs/blob/main/test-data/LICENSE.md).
