<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/segyrs/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/segyrs/main/docs/brand/mark-black.svg" alt="segyrs" width="120">
  </picture>
</p>

<h1 align="center">segyrs</h1>

<p align="center">
  Read, write, edit, and stream large SEG-Y seismic files from Python on a parallel Rust core.<br>
  <a href="https://cratongen.github.io/segyrs/">Docs</a> ·
  <a href="https://cratongen.github.io/segyrs/install/">Install</a> ·
  <a href="https://cratongen.github.io/segyrs/user-guide/">Guide</a> ·
  <a href="https://cratongen.github.io/segyrs/examples/explore-3d-volume/">Examples</a> ·
  <a href="https://cratongen.github.io/segyrs/case-studies/survey-qc-and-zarr/">Case studies</a> ·
  <a href="https://cratongen.github.io/segyrs/api/">API</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/segyrs/"><img src="https://img.shields.io/pypi/v/segyrs.svg" alt="PyPI"></a>
  <a href="https://github.com/cratongen/segyrs/actions/workflows/ci.yml"><img src="https://github.com/cratongen/segyrs/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/cratongen/segyrs/actions/workflows/docs.yml"><img src="https://github.com/cratongen/segyrs/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/cratongen/segyrs/actions/workflows/release.yml"><img src="https://github.com/cratongen/segyrs/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://github.com/cratongen/segyrs/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-black.svg" alt="License: Apache-2.0"></a>
</p>

`segyrs` reads, writes, edits in place, and streams SEG-Y rev 0, 1, 2.0, and 2.1 files across every CPU core. Open a file lazily, select traces by label or position, decode header columns in parallel, and receive NumPy arrays back. It renders sections to PNG in Jupyter directly from Rust without matplotlib, supports experimental object-store reads and Zarr v3 export in the same wheel, and provides an optional native wgpu viewer built from the repository. NumPy is the only Python runtime dependency.

## Install

```sh
pip install segyrs
```

`segyrs` publishes one `abi3` wheel per platform for Linux, macOS, and Windows on CPython 3.11 and newer. See the [install guide](https://cratongen.github.io/segyrs/install/) for the platform matrix, source builds from the sdist, and building the native viewer (`segyrs.view`) from a checkout with [mise](https://mise.jdx.dev/).

## Quick start

Write a small synthetic SEG-Y cube, open it lazily, decode one inline, and save a PNG section:

<!-- doc-block: setup -->
```python
import numpy as np
import segyrs

cube = np.random.default_rng(0).standard_normal((50, 60, 200)).astype(np.float32)
segyrs.create("survey.sgy", cube, sample_format="ibm_float32", sample_interval_us=4000,
              inline=np.arange(1000, 1050), crossline=np.arange(2000, 2060))
```

```python
vol = segyrs.open("survey.sgy")           # headers only; no sample byte is read yet
section = vol.sel(inline=1020).numpy()    # reads that inline's traces
vol.sel(inline=1020).plot().save("il1020.png")
```

Explore the worked examples for [3D volumes](https://cratongen.github.io/segyrs/examples/explore-3d-volume/), [pre-stack gathers and 2D lines](https://cratongen.github.io/segyrs/examples/prestack-and-2d/), and [writing and editing](https://cratongen.github.io/segyrs/examples/write-and-edit/), or read the [case studies](https://cratongen.github.io/segyrs/case-studies/survey-qc-and-zarr/) and [API reference](https://cratongen.github.io/segyrs/api/).

## Coding agent plugin

A coding agent that writes `segyrs` calls from memory often invents method names or writes slow per-trace loops. The bundled plugin states the library rules and directs the agent to inspect signatures from your installed version.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/segyrs
/plugin install segyrs@segyrs
```

In [Codex](https://developers.openai.com/codex) and the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/segyrs
codex plugin add segyrs@segyrs
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/segyrs/tree/main/packaging/plugin
```

## License

Apache-2.0 ([LICENSE](https://github.com/cratongen/segyrs/blob/main/LICENSE)). Wheels also carry `THIRD-PARTY-LICENSES.txt` for statically linked Rust crates. Test fixtures in `test-data/` carry their own licenses and are not packaged; see [test-data/LICENSE.md](https://github.com/cratongen/segyrs/blob/main/test-data/LICENSE.md).
