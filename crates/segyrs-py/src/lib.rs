//! PyO3 bindings for the segyrs reader (S-46).
//!
//! Every call that touches the file runs with the interpreter detached, so
//! other Python threads keep going while rayon uses the cores. Arrays are built
//! from the `Vec` the decoder filled: numpy takes ownership, nothing is copied.

use std::collections::HashMap;
use std::path::PathBuf;

use numpy::ndarray::{Array2, ArrayView1};
use numpy::{npyffi, IntoPyArray, PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyFileNotFoundError, PyIsADirectoryError, PyMemoryError, PyOSError,
    PyPermissionError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyTuple, PyType};

use segyrs::{
    ColumnValues, Error, Gain, HeaderDtype, HeaderField, HeaderSpec, Samples, ScanOptions,
};

macro_rules! add_fns {
    ($m:expr, $($f:ident),* $(,)?) => {
        $($m.add_function(pyo3::wrap_pyfunction!($f, $m)?)?;)*
    };
}

macro_rules! py_dict {
    ($py:expr, $($k:expr => $v:expr),* $(,)?) => {{
        let d = pyo3::types::PyDict::new($py);
        $(d.set_item($k, $v)?;)*
        d
    }};
}

mod interop;
mod ops;
mod view;
mod write;

macro_rules! py_exceptions {
    (
        plain { $($pname:ident : $pbase:ident => $pdoc:literal),* $(,)? }
        mapped { $($name:ident : $base:ident => $pat:pat => $doc:literal),* $(,)? }
    ) => {
        $(create_exception!(segyrs._segyrs, $pname, $pbase, $pdoc);)*
        $(create_exception!(segyrs._segyrs, $name, $base, $doc);)*

        fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
            let py = m.py();
            $(m.add(stringify!($pname), py.get_type::<$pname>())?;)*
            $(m.add(stringify!($name), py.get_type::<$name>())?;)*
            let os = os_errors(py)?;
            for (name, ty) in [
                ("SegyrsIOError", &os.io),
                ("PathNotFoundError", &os.not_found),
                ("PathPermissionError", &os.permission),
                ("PathIsDirectoryError", &os.directory),
                ("SegyrsValueError", &os.value),
                ("BudgetError", &os.budget),
            ] {
                m.add(name, ty.bind(py))?;
            }
            Ok(())
        }

        fn to_py(err: Error) -> PyErr {
            let msg = err.to_string();
            match err {
                $($pat => $name::new_err(msg),)*
                Error::Path { ref path, ref source, .. } => os_error(source, msg, Some(path)),
                Error::Io(ref source) if source.raw_os_error().is_none() => match source.kind() {
                    std::io::ErrorKind::InvalidInput => plain_error(|t| &t.value, source.to_string()),
                    std::io::ErrorKind::OutOfMemory => plain_error(|t| &t.budget, source.to_string()),
                    _ => os_error(source, msg, None),
                },
                Error::Io(ref source) => os_error(source, msg, None),
                Error::Invalid { problems } => Python::attach(|py| {
                    let e = ValidationError::new_err(msg);
                    let _ = e.value(py).setattr("problems", problems);
                    e
                }),
                _ => SegyrsError::new_err(msg),
            }
        }
    };
}

py_exceptions!(
    plain {
        SegyrsError: PyException => "Base class of every segyrs error.",
        UnsortedCoordinate: SegyrsError => "A drawn axis is not monotonic (raised by the viewer).",
        ValidationError: SegyrsError => "The validator found structural problems. `problems` lists them.",
    }
    mapped {
        GeometryError: SegyrsError => Error::Geometry { .. } => "Absurd grid span, or a grid selection where no grid was inferred.",
        GeometryAssumptionError: GeometryError => Error::GeometryAssumption { .. } => "A trace header contradicts the regular grid assumed at open. Reopen with scan=\"full\".",
        DuplicateKey: SegyrsError => Error::DuplicateKey { .. } => "Two traces share one (inline, crossline) slot.",
        EndianMismatch: SegyrsError => Error::EndianMismatch { .. } => "The byte-order signature and the decoded sizes disagree.",
        SampleCountMismatch: SegyrsError => Error::SampleCountMismatch { .. } => "File size is not the headers plus n_traces * stride.",
        NonUniformTraceLength: SegyrsError => Error::NonUniformTraceLength { .. } => "A per-trace sample count disagrees with the binary header.",
        TraceLengthError: SegyrsError => Error::TraceLength { .. } => "One trace's length disagrees with the stride.",
        FormatChangeError: SegyrsError => Error::FormatChange => "In-place format change, or a concat of unlike files.",
        Format4NeedsGain: SegyrsError => Error::Format4NeedsGain => "Format 4 opened without a gain convention.",
        UnknownFormat: SegyrsError => Error::UnknownFormat(_) => "The binary-header format code is not a known sample format.",
        TruncatedError: SegyrsError => Error::Truncated { .. } => "The file is shorter than its headers say.",
        NotSegyError: SegyrsError => Error::NotSegy(_) => "The bytes are not a SEG-Y file. The message says what they look like.",
        HeaderValueError: SegyrsError => Error::HeaderValue { .. } => "A header value does not fit its field.",
        SampleValueError: SegyrsError => Error::SampleValue { .. } => "A sample cannot be stored in the target format without changing its value.",
        SpecError: SegyrsError => Error::Spec(_) => "The description of a file to write is inconsistent. Nothing was written.",
    }
);

/// File-system errors are both a `SegyrsError` and the built-in `OSError`
/// subclass for their kind, so `except FileNotFoundError` works too.
struct OsErrors {
    io: Py<PyType>,
    not_found: Py<PyType>,
    permission: Py<PyType>,
    directory: Py<PyType>,
    value: Py<PyType>,
    budget: Py<PyType>,
}

static OS_ERRORS: PyOnceLock<OsErrors> = PyOnceLock::new();

fn os_errors(py: Python<'_>) -> PyResult<&OsErrors> {
    OS_ERRORS.get_or_try_init(py, || {
        let new_type = py.import("builtins")?.getattr("type")?;
        let make = |name: &str, bases: Bound<'_, PyTuple>, doc: &str| -> PyResult<Py<PyType>> {
            let ns = py_dict!(py, "__module__" => "segyrs", "__doc__" => doc);
            Ok(new_type
                .call1((name, bases, ns))?
                .cast_into::<PyType>()?
                .unbind())
        };
        let pair = |name: &str, other: Bound<'_, PyType>, doc: &str| {
            make(
                name,
                PyTuple::new(py, [py.get_type::<SegyrsError>(), other])?,
                doc,
            )
        };
        let io = pair(
            "SegyrsIOError",
            py.get_type::<PyOSError>(),
            "The file system refused a read or write. Also an OSError.",
        )?;
        let sub = |name: &str, os: Bound<'_, PyType>, doc: &str| {
            make(name, PyTuple::new(py, [io.bind(py).clone(), os])?, doc)
        };
        Ok(OsErrors {
            not_found: sub(
                "PathNotFoundError",
                py.get_type::<PyFileNotFoundError>(),
                "Nothing is at the path. Also a FileNotFoundError.",
            )?,
            permission: sub(
                "PathPermissionError",
                py.get_type::<PyPermissionError>(),
                "This user may not read or write the path. Also a PermissionError.",
            )?,
            directory: sub(
                "PathIsDirectoryError",
                py.get_type::<PyIsADirectoryError>(),
                "The path is a directory, not a file. Also an IsADirectoryError.",
            )?,
            value: pair(
                "SegyrsValueError",
                py.get_type::<PyValueError>(),
                "An argument segyrs cannot use. Also a ValueError.",
            )?,
            budget: pair(
                "BudgetError",
                py.get_type::<PyMemoryError>(),
                "The work needs more RAM than its budget allows. Raised before \
                 allocating. Also a MemoryError.",
            )?,
            io,
        })
    })
}

fn os_error(source: &std::io::Error, msg: String, path: Option<&std::path::Path>) -> PyErr {
    Python::attach(|py| {
        let types = match os_errors(py) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let ty = match source.kind() {
            std::io::ErrorKind::NotFound => &types.not_found,
            std::io::ErrorKind::PermissionDenied => &types.permission,
            std::io::ErrorKind::IsADirectory => &types.directory,
            _ => &types.io,
        };
        let errno = source.raw_os_error().unwrap_or(0);
        let ty = ty.bind(py).clone();
        match path {
            Some(p) => {
                let shown = format!(" {}", p.display());
                let msg = msg.replacen(&shown, "", 1);
                PyErr::from_type(ty, (errno, msg, p.to_string_lossy().into_owned()))
            }
            None => PyErr::from_type(ty, (errno, msg)),
        }
    })
}

fn plain_error(pick: impl Fn(&OsErrors) -> &Py<PyType>, msg: String) -> PyErr {
    Python::attach(|py| match os_errors(py) {
        Ok(types) => PyErr::from_type(pick(types).bind(py).clone(), (msg,)),
        Err(e) => e,
    })
}

fn samples_2d(py: Python<'_>, samples: Samples, rows: usize, cols: usize) -> PyResult<Py<PyAny>> {
    macro_rules! arr {
        ($($var:ident),*) => {
            match samples {
                $(Samples::$var(v) => Array2::from_shape_vec((rows, cols), v)
                    .map_err(|e| SegyrsError::new_err(e.to_string()))?
                    .into_pyarray(py)
                    .into_any()
                    .unbind(),)*
            }
        };
    }
    Ok(arr!(I8, U8, I16, U16, I32, U32, I64, U64, F32, F64))
}

fn column(py: Python<'_>, values: ColumnValues) -> Py<PyAny> {
    macro_rules! col {
        ($($var:ident),*) => {
            match values {
                $(ColumnValues::$var(v) => v.into_pyarray(py).into_any().unbind(),)*
            }
        };
    }
    col!(I8, I16, I32, I64, U16, U32, F64)
}

/// Borrow an immutable slice owned by `owner` as a read-only 1-D NumPy array
/// with zero allocation and zero copy. `owner` is attached as the array's
/// `base` so the backing storage stays alive for the lifetime of any view.
///
/// # Safety
/// The memory backing `slice` must remain valid, unmoved, and immutable for as
/// long as `owner` is alive.
unsafe fn readonly_view<'py, T: numpy::Element>(
    slice: &[T],
    owner: Bound<'py, PyAny>,
) -> Bound<'py, PyArray1<T>> {
    let view = ArrayView1::from(slice);
    let arr = PyArray1::borrow_from_array(&view, owner);
    // Clear NPY_ARRAY_WRITEABLE before returning so Python cannot mutate
    // immutable Rust storage.
    (*npyffi::_PyArray_GET_ITEM_DATA(arr.as_array_ptr().cast_const())).flags &=
        !npyffi::NPY_ARRAY_WRITEABLE;
    arr
}

macro_rules! header_dtypes {
    ($($var:ident => ($name:literal, $short:literal)),* $(,)?) => {
        fn header_dtype(name: &str) -> PyResult<HeaderDtype> {
            match name {
                $($name | $short => Ok(HeaderDtype::$var),)*
                _ => Err(PyValueError::new_err(format!(
                    "header dtype {name:?} is not one of int8, int16, int32, int64, uint16, uint32, float64"
                ))),
            }
        }

        fn dtype_name(dtype: HeaderDtype) -> &'static str {
            match dtype {
                $(HeaderDtype::$var => $name,)*
            }
        }
    };
}

header_dtypes!(
    I8  => ("int8",    "i1"),
    I16 => ("int16",   "i2"),
    I32 => ("int32",   "i4"),
    I64 => ("int64",   "i8"),
    U16 => ("uint16",  "u2"),
    U32 => ("uint32",  "u4"),
    F64 => ("float64", "f8"),
);

/// An open SEG-Y file. The Python `Volume` is the public surface; this is its engine.
#[pyclass(frozen, module = "segyrs._segyrs")]
struct File {
    inner: segyrs::File<interop::Source>,
}

#[pymethods]
impl File {
    #[new]
    #[pyo3(signature = (
        path, *, storage_options=None, sample_format=None, endian=None, gain=None,
        inline_byte=189, crossline_byte=193, offset_byte=37, scan="auto", index_cache=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        storage_options: Option<HashMap<String, String>>,
        sample_format: Option<&str>,
        endian: Option<&str>,
        gain: Option<&str>,
        inline_byte: u16,
        crossline_byte: u16,
        offset_byte: u16,
        scan: &str,
        index_cache: Option<PathBuf>,
    ) -> PyResult<Self> {
        let (options, scan) = segyrs::bridge::open_options(
            sample_format,
            endian,
            gain,
            inline_byte,
            crossline_byte,
            offset_byte,
            scan,
        )
        .map_err(PyValueError::new_err)?;
        let scan = ScanOptions { scan, index_cache };
        let inner = interop::open(py, &path, storage_options, &options, &scan)?;
        Ok(Self { inner })
    }

    /// This file's reader as a capsule for the viewer extension.
    fn reader<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        interop::export_reader(py, self)
    }

    #[getter]
    fn n_traces(&self) -> u64 {
        self.inner.layout().n_traces
    }

    #[getter]
    fn n_samples(&self) -> u32 {
        self.inner.layout().n_samples
    }

    #[getter]
    fn sample_interval_us(&self) -> u32 {
        self.inner.layout().sample_interval_us
    }

    #[getter]
    fn sample_format(&self) -> &'static str {
        self.inner.format().name()
    }

    #[getter]
    fn binary_format_code(&self) -> u16 {
        self.inner.layout().binary_format_code
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.format().numpy_dtype()
    }

    #[getter]
    fn source_endian(&self) -> &'static str {
        self.inner.endian().as_str()
    }

    #[getter]
    fn revision(&self) -> &'static str {
        self.inner.layout().revision.as_str()
    }

    #[getter]
    fn measurement_system(&self) -> u16 {
        self.inner.layout().measurement_system
    }

    #[getter]
    fn gain(&self) -> Option<&'static str> {
        self.inner.gain().map(Gain::as_str)
    }

    #[getter]
    fn data_start(&self) -> u64 {
        self.inner.layout().data_start
    }

    #[getter]
    fn extra_trace_header_blocks(&self) -> u16 {
        self.inner.layout().extra_trace_header_blocks
    }

    /// How many traces have had sample bytes read. Open leaves it at zero.
    #[getter]
    fn samples_read(&self) -> u64 {
        self.inner.samples_read()
    }

    #[getter]
    fn path(&self) -> PathBuf {
        self.inner.path().to_path_buf()
    }

    /// `[(encoding, cards, raw_bytes), ...]`, one entry per 3200-byte block.
    fn textual_header<'py>(
        &self,
        py: Python<'py>,
    ) -> Vec<(&'static str, Vec<String>, Bound<'py, PyBytes>)> {
        self.inner
            .textual_header()
            .iter()
            .map(|b| {
                (
                    b.encoding.as_str(),
                    b.cards.clone(),
                    PyBytes::new(py, &b.raw),
                )
            })
            .collect()
    }

    fn binary_header_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.binary_header_bytes())
    }

    /// On-disk standard 240-byte trace header, file byte order (S-23).
    fn header_bytes<'py>(&self, py: Python<'py>, trace: u64) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.inner.header_bytes(trace))
            .map_err(to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn geometry<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let f = &slf.get().inner;
        let g = f.geometry();
        let axes: Vec<&str> = g.axes.iter().map(|a| a.as_str()).collect();
        let mut flat = Vec::with_capacity(g.missing_pairs.len() * 2);
        for &(i, x) in &g.missing_pairs {
            flat.push(i);
            flat.push(x);
        }
        let pairs = Array2::from_shape_vec((g.missing_pairs.len(), 2), flat)
            .map_err(|e| SegyrsError::new_err(e.to_string()))?;
        // SAFETY: `File` is a frozen `#[pyclass]`; `g.inlines`, `g.crosslines`,
        // and `g.offsets` are immutable `Vec`s owned by `self.inner.geometry`
        // that never reallocate or mutate after open, and `slf` is attached as
        // each array's `base`. `readonly_view` clears `NPY_ARRAY_WRITEABLE`.
        let inlines = unsafe { readonly_view(&g.inlines, slf.clone().into_any()) };
        let crosslines = unsafe { readonly_view(&g.crosslines, slf.clone().into_any()) };
        let offsets = unsafe { readonly_view(&g.offsets, slf.clone().into_any()) };
        Ok(py_dict!(
            py,
            "kind" => g.kind.as_str(),
            "inline_byte" => g.inline_byte,
            "crossline_byte" => g.crossline_byte,
            "offset_byte" => g.offset_byte,
            "inlines" => inlines,
            "crosslines" => crosslines,
            "offsets" => offsets,
            "axes" => axes,
            "missing_pairs" => pairs.into_pyarray(py),
            "source" => f.geometry_source().as_str(),
        ))
    }

    /// The header words open scanned, as read-only zero-copy numpy views.
    /// After an assumed-grid open this runs the full header scan, which also
    /// checks the grid.
    fn scanned_columns<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let f = &slf.get().inner;
        py.detach(|| {
            f.verify_geometry()?;
            // Ensure the OnceLock<TraceCols> is initialized with the GIL detached.
            let _ = f.inline();
            Ok(())
        })
        .map_err(to_py)?;
        let d = PyDict::new(py);
        macro_rules! put {
            ($($k:ident),*) => {
                $(
                    // SAFETY: `File` is a frozen `#[pyclass]`; `f.$k()` borrows
                    // an immutable `Vec` inside `OnceLock<TraceCols>` that never
                    // reallocates or mutates once initialized, and `slf` is set
                    // as the array's `base`. `readonly_view` clears
                    // `NPY_ARRAY_WRITEABLE`.
                    let arr = unsafe { readonly_view(f.$k(), slf.clone().into_any()) };
                    d.set_item(stringify!($k), arr)?;
                )*
            };
        }
        put!(inline, crossline, offset, scalco, cdp_x, cdp_y, trace_id);
        Ok(d)
    }

    /// The standard field table as `[(name, byte, dtype), ...]`.
    #[staticmethod]
    fn standard_fields() -> Vec<(String, u16, &'static str)> {
        HeaderSpec::standard()
            .fields
            .into_iter()
            .map(|f| (f.name.unwrap_or_default(), f.byte, dtype_name(f.dtype)))
            .collect()
    }

    /// One parallel columnar scan of the listed `(name, byte, dtype)` fields.
    fn header_columns<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<(String, u16, String)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fields = fields
            .into_iter()
            .map(|(name, byte, dtype)| Ok(HeaderField::new(byte, header_dtype(&dtype)?, name)))
            .collect::<PyResult<Vec<_>>>()?;
        let spec = HeaderSpec { fields };
        let cols = py
            .detach(|| self.inner.par_header_columns(&spec))
            .map_err(to_py)?;
        let d = PyDict::new(py);
        for col in cols.into_columns() {
            d.set_item(col.name, column(py, col.values))?;
        }
        Ok(d)
    }

    /// Samples `start..stop` of each trace in `traces`, shape `(len(traces), stop - start)`.
    fn read(
        &self,
        py: Python<'_>,
        traces: PyReadonlyArray1<'_, i64>,
        start: usize,
        stop: usize,
    ) -> PyResult<Py<PyAny>> {
        let raw = traces.as_slice()?;
        let n = self.inner.layout().n_traces;
        let rows = raw.len();
        let samples = py
            .detach(|| {
                let list =
                    write::validate_traces_as_u64(raw, n).map_err(write::TraceRunErr::Index)?;
                self.inner
                    .read_window(list, start, stop)
                    .map_err(write::TraceRunErr::Core)
            })
            .map_err(|e| e.into_py(n))?;
        samples_2d(py, samples, rows, stop.saturating_sub(start))
    }

    /// File trace numbers carrying `(inline, crossline)`, in file order (S-15).
    fn lookup(&self, py: Python<'_>, inline: i32, crossline: i32) -> Py<PyAny> {
        let hits: Vec<i64> = py.detach(|| {
            self.inner
                .trace_index()
                .get(inline, crossline)
                .map(|s| s.iter().map(|&t| i64::from(t)).collect())
                .unwrap_or_default()
        });
        hits.into_pyarray(py).into_any().unbind()
    }
}

#[pymodule]
fn _segyrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<File>()?;
    register_exceptions(m)?;
    view::register(m)?;
    interop::register(m)?;
    write::register(m)?;
    ops::register(m)?;
    Ok(())
}
