# API overview

`segyrs` exports one flat namespace listed in `segyrs.__all__`. All options are keyword-only, and NumPy is the only Python runtime dependency.

## Entry points

| Symbol | Role |
| --- | --- |
| `segyrs.open` | Open a local SEG-Y file or object-store URL lazily as a `Volume`. |
| `segyrs.create` | Write a new SEG-Y file from a 2D, 3D, or 4D NumPy array or a `__minetypes__` protocol object. |
| `segyrs.edit` | Open an existing SEG-Y file for in-place header, block, or trace edits. |
| `segyrs.validate` | Check structural headers and file byte length without decoding samples. |
| `segyrs.concat` | Concatenate compatible SEG-Y files into one output file inside a RAM budget. |
| `segyrs.view` | Open the experimental native viewer window from a checkout built with `mise run build`. |

## Reference pages

- [Volume and geometry](volume.md): `segyrs.open`, `Volume`, and `Geometry`.
- [Writing and editing](writing.md): `segyrs.create`, `segyrs.edit`, `Editor`, `segyrs.validate`, and `segyrs.concat`.
- [Viewing and errors](viewing-and-errors.md): `Picture`, `segyrs.view`, and the `SegyrsError` hierarchy.
