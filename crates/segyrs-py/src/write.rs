//! Bindings for the M2 write path: `create`, copies of a selection, `validate`,
//! and the in-place `Editor`.
//!
//! Every call that writes or reads runs with the interpreter detached. Numpy
//! arrays are borrowed as slices, never copied, for the length of the call.

use std::path::PathBuf;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use segyrs::bridge;
use segyrs::write::{self as w, HeaderValues, NewFile, Overlay, SampleData, Scalars, WriteOptions};
use segyrs::{HeaderField, TextEncoding};

use crate::{header_dtype, to_py, File};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Editor>()?;
    add_fns!(m, create, write_from, validate);
    Ok(())
}

fn value_err(e: segyrs::Error) -> PyErr {
    PyValueError::new_err(bridge::python_error(&e).1)
}

/// Validate that every trace number in `raw` is in `0..n` and reinterpret as `&[u64]`
/// with zero allocation and zero copy.
pub(crate) fn validate_traces_as_u64(raw: &[i64], n: u64) -> Result<&[u64], i64> {
    // Any negative `i64` casts to `>= (i64::MAX as u64) + 1`, so clamping the
    // upper bound makes the single unsigned comparison reject negatives and
    // values `>= n` branchlessly for all `n: u64`.
    let limit = n.min((i64::MAX as u64) + 1);
    for &t in raw {
        if (t as u64) >= limit {
            return Err(t);
        }
    }
    // SAFETY: Every element `t` satisfies `0 <= t <= i64::MAX`, so its bit
    // pattern is identical as `u64`. `i64` and `u64` share size (8) and
    // alignment (8), and the returned slice borrows `raw` immutably.
    Ok(unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u64>(), raw.len()) })
}

pub(crate) fn trace_index_err(bad: i64, n: u64) -> PyErr {
    PyIndexError::new_err(format!("trace {bad} is outside 0..{n}"))
}

/// Error returned from a `py.detach` closure that validates trace indices
/// before calling a `segyrs` core operation.
pub(crate) enum TraceRunErr {
    Index(i64),
    Core(segyrs::Error),
}

impl TraceRunErr {
    pub(crate) fn into_py(self, n: u64) -> PyErr {
        match self {
            Self::Index(bad) => trace_index_err(bad, n),
            Self::Core(err) => to_py(err),
        }
    }
}

/// One header field to write, as Python hands it over:
/// `(byte, dtype, name, values, scalars)`. `values` is int64 or float64,
/// `scalars` (int16) makes the float values coordinates in real units.
type OverlayArg<'py> = (
    u16,
    String,
    String,
    Bound<'py, PyAny>,
    Option<PyReadonlyArray1<'py, i16>>,
);

enum Vals<'py> {
    I64(PyReadonlyArray1<'py, i64>),
    F64(PyReadonlyArray1<'py, f64>),
    Scaled(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, i16>),
}

/// An overlay whose arrays stay borrowed while the write runs.
pub(crate) struct HeldOverlay<'py> {
    field: HeaderField,
    vals: Vals<'py>,
}

impl HeldOverlay<'_> {
    fn overlay(&self) -> PyResult<Overlay<'_>> {
        let values = match &self.vals {
            Vals::I64(a) => HeaderValues::I64(a.as_slice()?),
            Vals::F64(a) => HeaderValues::F64(a.as_slice()?),
            Vals::Scaled(v, s) => HeaderValues::Scaled {
                values: v.as_slice()?,
                scalars: Scalars::PerTrace(s.as_slice()?),
            },
        };
        Ok(Overlay {
            field: self.field.clone(),
            values,
        })
    }
}

pub(crate) fn hold_overlays<'py>(args: Vec<OverlayArg<'py>>) -> PyResult<Vec<HeldOverlay<'py>>> {
    args.into_iter()
        .map(|(byte, dtype, name, values, scalars)| {
            let field = HeaderField::new(byte, header_dtype(&dtype)?, name);
            let vals = match scalars {
                Some(s) => Vals::Scaled(values.extract()?, s),
                None => match values.extract::<PyReadonlyArray1<'py, i64>>() {
                    Ok(a) => Vals::I64(a),
                    Err(_) => Vals::F64(values.extract()?),
                },
            };
            Ok(HeldOverlay { field, vals })
        })
        .collect()
}

fn overlays<'a>(held: &'a [HeldOverlay<'_>]) -> PyResult<Vec<Overlay<'a>>> {
    held.iter().map(HeldOverlay::overlay).collect()
}

macro_rules! held2 {
    ($($var:ident : $ty:ty),* $(,)?) => {
        /// A 2D C-contiguous sample array of any numeric dtype, borrowed.
        pub(crate) enum Held2<'py> {
            $($var(PyReadonlyArray2<'py, $ty>),)*
        }

        impl<'py> Held2<'py> {
            pub(crate) fn new(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
                $(if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, $ty>>() {
                    return Ok(Self::$var(a));
                })*
                Err(PyValueError::new_err(
                    "samples must be a 2D numpy array of an integer or float dtype",
                ))
            }

            pub(crate) fn shape(&self) -> (usize, usize) {
                let s = match self {
                    $(Self::$var(a) => a.shape(),)*
                };
                (s[0], s[1])
            }

            pub(crate) fn data(&self) -> PyResult<SampleData<'_>> {
                Ok(match self {
                    $(Self::$var(a) => SampleData::$var(a.as_slice()?),)*
                })
            }
        }
    };
}

held2!(
    F32: f32, F64: f64, I16: i16, I32: i32, I8: i8,
    U8: u8, U16: u16, U32: u32, I64: i64, U64: u64,
);

/// Write a new file from a `(traces, samples)` array and header overlays.
#[pyfunction]
#[pyo3(signature = (
    path, samples, sample_interval_us, sample_format, *,
    endian=None, overlays=Vec::new(), text=None, sync=true,
))]
#[allow(clippy::too_many_arguments)]
fn create(
    py: Python<'_>,
    path: PathBuf,
    samples: Bound<'_, PyAny>,
    sample_interval_us: u32,
    sample_format: &str,
    endian: Option<&str>,
    overlays: Vec<OverlayArg<'_>>,
    text: Option<Vec<String>>,
    sync: bool,
) -> PyResult<u64> {
    let format = bridge::parse_format(sample_format).map_err(value_err)?;
    let endian = endian
        .map(bridge::parse_endian)
        .transpose()
        .map_err(value_err)?;
    let held = Held2::new(&samples)?;
    let (rows, cols) = held.shape();
    let ns = u32::try_from(cols)
        .map_err(|_| PyValueError::new_err(format!("{cols} samples per trace is too many")))?;
    let held_overlays = hold_overlays(overlays)?;
    let mut spec = NewFile::new(rows as u64, ns, sample_interval_us);
    if let Some(cards) = text {
        let cards: Vec<&str> = cards.iter().map(String::as_str).collect();
        spec.text = w::text_block(&cards, TextEncoding::Ebcdic).map_err(to_py)?;
    }
    spec.samples = Some(held.data()?);
    spec.overlays = self::overlays(&held_overlays)?;
    let options = WriteOptions {
        sample_format: Some(format),
        endian,
        sync,
        ..WriteOptions::default()
    };
    py.detach(|| w::create(&path, &spec, &options))
        .map_err(to_py)
}

/// Copy traces `traces` (all when `None`), samples `first_sample..first_sample + n_samples`,
/// of `file` to `path`, optionally in another sample format or byte order.
#[pyfunction]
#[pyo3(signature = (
    file, path, *, traces=None, first_sample=0, n_samples=None,
    sample_format=None, endian=None, overlays=Vec::new(), sync=true,
))]
#[allow(clippy::too_many_arguments)]
fn write_from(
    py: Python<'_>,
    file: PyRef<'_, File>,
    path: PathBuf,
    traces: Option<PyReadonlyArray1<'_, i64>>,
    first_sample: u32,
    n_samples: Option<u32>,
    sample_format: Option<&str>,
    endian: Option<&str>,
    overlays: Vec<OverlayArg<'_>>,
    sync: bool,
) -> PyResult<u64> {
    let src = &file.inner;
    let layout = src.layout();
    let n = layout.n_traces;
    let raw_traces = traces.as_ref().map(|t| t.as_slice()).transpose()?;
    let held_overlays = hold_overlays(overlays)?;
    let ov = self::overlays(&held_overlays)?;
    let options = WriteOptions {
        sample_format: sample_format
            .map(bridge::parse_format)
            .transpose()
            .map_err(value_err)?,
        endian: endian
            .map(bridge::parse_endian)
            .transpose()
            .map_err(value_err)?,
        sync,
        ..WriteOptions::default()
    };
    let target_ns = n_samples.unwrap_or(layout.n_samples - first_sample.min(layout.n_samples));
    py.detach(|| {
        let list = raw_traces
            .map(|r| validate_traces_as_u64(r, n))
            .transpose()
            .map_err(TraceRunErr::Index)?;
        let mut spec = NewFile::from_file(src).map_err(TraceRunErr::Core)?;
        if let Some(list) = list {
            spec.n_traces = list.len() as u64;
        }
        spec.n_samples = target_ns;
        if let Some(s) = spec.source.as_mut() {
            s.traces = list;
            s.first_sample = first_sample;
        }
        spec.overlays = ov;
        w::create(&path, &spec, &options).map_err(TraceRunErr::Core)
    })
    .map_err(|e| e.into_py(n))
}

/// Check the file's structure. Returns its layout, or raises `ValidationError`.
#[pyfunction]
fn validate<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let l = py.detach(|| w::validate(&path)).map_err(to_py)?;
    Ok(py_dict!(
        py,
        "revision" => l.revision.as_str(),
        "sample_format" => l.sample_format.name(),
        "binary_format_code" => l.binary_format_code,
        "endian" => l.source_endian.as_str(),
        "n_traces" => l.n_traces,
        "n_samples" => l.n_samples,
        "sample_interval_us" => l.sample_interval_us,
        "extended_textual_blocks" => l.extended_textual_blocks,
        "extra_trace_header_blocks" => l.extra_trace_header_blocks,
        "data_start" => l.data_start,
    ))
}

/// In-place edits of one file. The Python `segyrs.edit` wraps it.
#[pyclass(module = "segyrs._segyrs")]
pub(crate) struct Editor {
    inner: Option<w::Editor>,
}

impl Editor {
    fn get(&mut self) -> PyResult<&mut w::Editor> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the editor is closed"))
    }
}

#[pymethods]
impl Editor {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| w::Editor::open(&path)).map_err(to_py)?;
        Ok(Self { inner: Some(inner) })
    }

    #[getter]
    fn n_traces(&mut self) -> PyResult<u64> {
        Ok(self.get()?.layout().n_traces)
    }

    #[getter]
    fn n_samples(&mut self) -> PyResult<u32> {
        Ok(self.get()?.layout().n_samples)
    }

    #[getter]
    fn sample_format(&mut self) -> PyResult<&'static str> {
        Ok(self.get()?.layout().sample_format.name())
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_none()
    }

    /// Header fields on every trace, or on `traces` (one value per listed trace).
    #[pyo3(signature = (overlays, traces=None))]
    fn write_header_columns(
        &mut self,
        py: Python<'_>,
        overlays: Vec<OverlayArg<'_>>,
        traces: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<()> {
        let ed = self.get()?;
        let n = ed.layout().n_traces;
        let raw_traces = traces.as_ref().map(|t| t.as_slice()).transpose()?;
        let held = hold_overlays(overlays)?;
        let ov = self::overlays(&held)?;
        let ed = &*ed;
        py.detach(|| {
            let list = raw_traces
                .map(|r| validate_traces_as_u64(r, n))
                .transpose()
                .map_err(TraceRunErr::Index)?;
            ed.write_header_columns(&ov, list)
                .map_err(TraceRunErr::Core)
        })
        .map_err(|e| e.into_py(n))
    }

    /// Samples of traces `first .. first + len(samples)`, encoded in the file's format.
    fn write_traces(
        &mut self,
        py: Python<'_>,
        first: u64,
        samples: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let ed = self.get()?;
        let held = Held2::new(&samples)?;
        let (_, cols) = held.shape();
        let ns = ed.layout().n_samples as usize;
        if cols != ns {
            return Err(crate::TraceLengthError::new_err(format!(
                "samples have {cols} columns, the file has {ns} samples per trace"
            )));
        }
        let data = held.data()?;
        let ed = &*ed;
        py.detach(|| ed.write_traces(first, data)).map_err(to_py)
    }

    fn write_binary_header(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        let ed = self.get()?;
        py.detach(|| ed.write_binary_header(data)).map_err(to_py)
    }

    fn write_textual_block(&mut self, py: Python<'_>, index: usize, data: &[u8]) -> PyResult<()> {
        let ed = self.get()?;
        py.detach(|| ed.write_textual_block(index, data))
            .map_err(to_py)
    }

    fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let ed = self.get()?;
        py.detach(|| ed.sync()).map_err(to_py)
    }

    /// Release the file. A closed editor refuses further calls.
    fn close(&mut self) {
        self.inner = None;
    }
}
