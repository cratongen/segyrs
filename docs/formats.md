# Sample formats

Binary-header bytes 3225-3226 store the SEG-Y sample format code. `segyrs` decodes that format into the exact NumPy dtype that holds its values without loss. Pass `sample_format=` to `segyrs.open` when a file carries a wrong or nonstandard header code. The original code remains visible in `attrs["binary_format_code"]`, while `attrs["sample_format"]` records the format used to decode.

Integers stay integers with no silent promotion to `float64`. IBM float (code 1) decodes to `float32`, with overflow mapped to infinity rather than NaN. Three-byte integers (codes 7 and 15) decode to `int32` and `uint32` so full 24-bit precision survives.

Code 4 (fixed-point with gain, marked obsolete by SEG) uses opposite exponent signs in rev 0 and rev 2. `segyrs` raises `Format4NeedsGain` unless you pass `gain="rev0"` (`value * 2^gain`) or `gain="rev2"` (`value * 2^-gain`).

Unassigned codes (13 and 14) and unknown codes raise `UnknownFormat`. Byte order is independent of the sample format code; see [Reading and geometry](user-guide.md).

## Format code table

Rev 0 (1975) defined codes 1 through 4. Rev 1 (2002) added codes 5 and 8. Rev 2.0 (2017) assigned codes 6, 7, 9, 10, 11, 12, 15, and 16. Rev 2.1 (2023) added no new sample format codes.

| Code | Name | Bytes | On disk | Added in | NumPy dtype |
| --- | --- | --- | --- | --- | --- |
| 1 | `ibm_float32` | 4 | IBM hexadecimal floating point | rev 0 (1975) | `float32` |
| 2 | `int32` | 4 | Two's complement signed integer | rev 0 (1975) | `int32` |
| 3 | `int16` | 2 | Two's complement signed integer | rev 0 (1975) | `int16` |
| 4 | `fixed_point_gain` | 4 | Fixed point with gain | rev 0 (1975) | `float64` (requires `gain=`) |
| 5 | `ieee_float32` | 4 | IEEE binary32 | rev 1 (2002) | `float32` |
| 6 | `ieee_float64` | 8 | IEEE binary64 | rev 2.0 (2017) | `float64` |
| 7 | `int24` | 3 | Two's complement signed integer | rev 2.0 (2017) | `int32` |
| 8 | `int8` | 1 | Two's complement signed integer | rev 1 (2002) | `int8` |
| 9 | `int64` | 8 | Two's complement signed integer | rev 2.0 (2017) | `int64` |
| 10 | `uint32` | 4 | Unsigned integer | rev 2.0 (2017) | `uint32` |
| 11 | `uint16` | 2 | Unsigned integer | rev 2.0 (2017) | `uint16` |
| 12 | `uint64` | 8 | Unsigned integer | rev 2.0 (2017) | `uint64` |
| 13 | | | Unassigned | | Raises `UnknownFormat` |
| 14 | | | Unassigned | | Raises `UnknownFormat` |
| 15 | `uint24` | 3 | Unsigned integer | rev 2.0 (2017) | `uint32` |
| 16 | `uint8` | 1 | Unsigned integer | rev 2.0 (2017) | `uint8` |

`sample_format=` also accepts decimal code strings (`"1"`, `"5"`) and the aliases `ibm`, `ibm32`, `ieee32`, `float32`, `ieee64`, `float64`, and `gain`.

## Format preservation on write

`Volume.to_segy` preserves the source format by default, so an IBM file stays IBM bit for bit. Pass `sample_format=` to convert explicitly. `segyrs.create` requires `sample_format=` because `segyrs` never guesses a target encoding. See [Writing and editing](writing.md) for rounding and integer conversion rules.
