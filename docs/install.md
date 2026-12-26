# Install

Install `segyrs` from PyPI on Python 3.11 or newer:

```bash
pip install segyrs
```

That wheel installs the complete 0.1.0 release: lazy reading, label selection, parallel header column scans, writing, in-place editing, streaming whole-volume kernels, built-in PNG rendering (`Volume.plot`), experimental object-store reads (`s3://`, `gs://`, `az://`, `http(s)://`, `file://`), and experimental Zarr v3 export (`Volume.to_zarr`). NumPy 2 is the only Python runtime dependency, and there are no optional extras.

## Supported platforms and wheels

Each platform gets one `cp311-abi3` wheel that works on CPython 3.11 through 3.15. All Rust code links statically into one native extension (`_segyrs.abi3.so` or `_segyrs.pyd`) with no sidecar DLLs.

| Platform | Wheel tag | Minimum OS |
| --- | --- | --- |
| Linux x86_64 (glibc) | `manylinux_2_28_x86_64` | glibc 2.28 (RHEL 8, Debian 10, Ubuntu 18.10) |
| Linux aarch64 (glibc) | `manylinux_2_28_aarch64` | glibc 2.28 |
| Linux x86_64 (musl) | `musllinux_1_2_x86_64` | musl 1.2 (Alpine 3.13) |
| macOS Intel | `macosx_10_15_x86_64` | macOS 10.15 |
| macOS Apple silicon | `macosx_11_0_arm64` | macOS 11 |
| Windows x64 | `win_amd64` | Windows 10 |

PyPy and free-threaded CPython builds (`3.13t`, `3.14t`) do not use `abi3` wheels and fall back to building from the source distribution. There is no conda-forge package yet.

## Build from source

To build from the PyPI source distribution on another platform or Python build, run:

```bash
pip install segyrs --no-binary segyrs
```

Building from source requires:

- Rust 1.89 or newer (`rustup.rs`), matching the `rust-version` of `segyrs-py`.
- A C compiler (Xcode Command Line Tools on macOS, Visual Studio C++ Build Tools on Windows, or gcc/clang on Linux) for `aws-lc-sys`.

You do not need CMake, NASM, or libclang. `pip` fetches `maturin` automatically as the build backend.

## Native viewer window (from a checkout)

The experimental interactive viewer window (`segyrs.view`) lives in the `segyrs-view` extension (`crates/segyrs-view-py`) and is not included in the 0.1.0 PyPI wheel. `Volume.plot()` works without it.

To build both `segyrs` and the native viewer from a repository checkout using [mise](https://mise.jdx.dev/):

```bash
git clone https://github.com/cratongen/segyrs.git
cd segyrs
mise install
mise run build
```

Without that extension installed, `segyrs.view()` raises `ImportError` explaining how to build it.

## Coding agent plugin

Install the `segyrs` plugin if you use a coding agent so it checks installed signatures and avoids slow per-trace Python loops.

In Claude Code:

```text
/plugin marketplace add cratongen/segyrs
/plugin install segyrs@segyrs
```

In Codex and the ChatGPT desktop app:

```bash
codex plugin marketplace add cratongen/segyrs
codex plugin add segyrs@segyrs
```

In Antigravity:

```bash
agy plugin install https://github.com/cratongen/segyrs/tree/main/packaging/plugin
```

## Verify your installation

Run this check after installing to confirm the package version and native extension:

```python
import numpy as np
import segyrs

print(segyrs.__version__)
cube = np.zeros((2, 3, 4), dtype=np.float32)
segyrs.create("check.sgy", cube, sample_format="ieee_float32", sample_interval_us=4000)
vol = segyrs.open("check.sgy")
assert vol.shape == (2, 3, 4)
assert vol.traces_read == 0
```
