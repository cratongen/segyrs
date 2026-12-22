//! Bindings for the M3 whole-volume operations.
//!
//! Operations that produce a file stream through `segyrs::write::FileSink`,
//! the M2 writer behind the `TraceSink` contract: chunks sized from the RAM
//! budget go straight to a temp file that is renamed into place at the end.
//! Nothing holds the whole output in memory.

use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt};

use segyrs::ops::{self, Budget, Crop, Predicate, ResortOptions, SortKey, SortStrategy};
use segyrs::write::FileSink;

use crate::write::{validate_traces_as_u64, TraceRunErr};
use crate::{samples_2d, to_py, File};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_fns!(
        m,
        crop,
        filter,
        resort,
        slice_horizon,
        to_regular,
        to_regular_file,
        concat,
        stats,
        rms,
        clip,
        check_budget
    );
    Ok(())
}

fn with_sink<T: Send>(
    py: Python<'_>,
    path: &Path,
    sync: bool,
    f: impl FnOnce(&mut FileSink) -> segyrs::Result<T> + Send,
) -> PyResult<T> {
    py.detach(|| {
        let mut sink = FileSink::new(path, sync);
        f(&mut sink)
    })
    .map_err(to_py)
}

/// Raise `BudgetError` when `need` bytes do not fit `budget`. Nothing is allocated.
///
/// `budget` is `None` (half the available RAM), an int of bytes, or a float in (0, 1].
#[pyfunction]
#[pyo3(signature = (need, budget=None))]
fn check_budget(need: u64, budget: Option<Bound<'_, PyAny>>) -> PyResult<()> {
    self::budget(budget.as_ref())?
        .check(u128::from(need), "the selection")
        .map_err(to_py)
}

/// `None`: half the available RAM. An int: that many bytes. A float in (0, 1]:
/// that fraction of the available RAM.
fn budget(value: Option<&Bound<'_, PyAny>>) -> PyResult<Budget> {
    let Some(v) = value else {
        return Budget::from_available().map_err(to_py);
    };
    if v.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "budget must be an int of bytes or a float in (0, 1], not bool",
        ));
    }
    if let Ok(bytes) = v.extract::<u64>() {
        if bytes == 0 {
            return Err(PyValueError::new_err(
                "budget must be a positive number of bytes",
            ));
        }
        return Ok(Budget::bytes(bytes));
    }
    if let Ok(signed) = v.extract::<i64>() {
        if signed <= 0 {
            return Err(PyValueError::new_err(
                "budget must be a positive number of bytes",
            ));
        }
        return Ok(Budget::bytes(signed as u64));
    }
    if v.is_instance_of::<PyInt>() {
        let neg = v.lt(0i32).unwrap_or(false);
        return Err(PyValueError::new_err(if neg {
            "budget must be a positive number of bytes"
        } else {
            "budget byte count exceeds u64::MAX"
        }));
    }
    let f: f64 = v
        .extract()
        .map_err(|_| PyValueError::new_err("budget is None, an int of bytes, or a fraction"))?;
    if !(f > 0.0 && f <= 1.0) {
        return Err(PyValueError::new_err(format!(
            "budget fraction {f} is not in (0, 1]"
        )));
    }
    Budget::fraction_of_available(f).map_err(to_py)
}

fn run_with_traces<T: Send>(
    py: Python<'_>,
    n: u64,
    traces: Option<&PyReadonlyArray1<'_, i64>>,
    f: impl FnOnce(&[u64]) -> segyrs::Result<T> + Send,
) -> PyResult<T> {
    let raw = traces.map(|t| t.as_slice()).transpose()?;
    py.detach(|| {
        let owned;
        let list = match raw {
            Some(r) => validate_traces_as_u64(r, n).map_err(TraceRunErr::Index)?,
            None => {
                owned = (0..n).collect::<Vec<u64>>();
                &owned
            }
        };
        f(list).map_err(TraceRunErr::Core)
    })
    .map_err(|e| e.into_py(n))
}

fn run_with_traces_sink<T: Send>(
    py: Python<'_>,
    n: u64,
    traces: Option<&PyReadonlyArray1<'_, i64>>,
    path: &Path,
    sync: bool,
    f: impl FnOnce(&[u64], &mut FileSink) -> segyrs::Result<T> + Send,
) -> PyResult<T> {
    run_with_traces(py, n, traces, |list| {
        let mut sink = FileSink::new(path, sync);
        f(list, &mut sink)
    })
}

/// Reinterpret a `Vec<u64>` of trace numbers (`< n_traces <= i64::MAX`) as
/// `Vec<i64>` in O(1) with zero allocation and zero copy.
fn vec_u64_to_i64(v: Vec<u64>) -> Vec<i64> {
    const {
        assert!(size_of::<u64>() == size_of::<i64>());
        assert!(align_of::<u64>() == align_of::<i64>());
    }
    debug_assert!(v.iter().all(|&t| t <= i64::MAX as u64));
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `u64` and `i64` have identical size and alignment, `v` came from
    // the global allocator, `ManuallyDrop` prevents double-free, and every
    // trace index returned by `ops::filter` is `< n_traces <= i64::MAX as u64`.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<i64>(), v.len(), v.capacity()) }
}

/// Keep `traces` and samples `start..stop` of `file`, written to `path`.
#[pyfunction]
#[pyo3(signature = (file, path, traces, start=None, stop=None, *, rezero_time=false, budget=None, sync=true))]
#[allow(clippy::too_many_arguments)]
fn crop(
    py: Python<'_>,
    file: PyRef<'_, File>,
    path: PathBuf,
    traces: Option<PyReadonlyArray1<'_, i64>>,
    start: Option<usize>,
    stop: Option<usize>,
    rezero_time: bool,
    budget: Option<Bound<'_, PyAny>>,
    sync: bool,
) -> PyResult<u64> {
    let src = &file.inner;
    let layout = src.layout();
    let ns = layout.n_samples as usize;
    let window = match (start, stop) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(0)..b.unwrap_or(ns)),
    };
    let spec = Crop {
        samples: window,
        rezero_time,
    };
    let b = self::budget(budget.as_ref())?;
    run_with_traces_sink(
        py,
        layout.n_traces,
        traces.as_ref(),
        &path,
        sync,
        |list, s| ops::crop(src, list, &spec, b, s),
    )
}

/// `(field, min, max, values)`.
type PredicateArg = (String, Option<f64>, Option<f64>, Option<Vec<f64>>);

/// Trace numbers whose headers pass every predicate. Each predicate is
/// `(field, min, max, values)`: a range when `values` is `None`, else a set.
#[pyfunction]
fn filter(
    py: Python<'_>,
    file: PyRef<'_, File>,
    predicates: Vec<PredicateArg>,
) -> PyResult<Py<PyAny>> {
    let preds: Vec<Predicate> = predicates
        .into_iter()
        .map(|(field, min, max, values)| match values {
            Some(v) => Predicate::is_in(field, v),
            None => Predicate::range(field, min, max),
        })
        .collect();
    let src = &file.inner;
    let hits = py.detach(|| ops::filter(src, &preds)).map_err(to_py)?;
    let hits = vec_u64_to_i64(hits);
    Ok(hits.into_pyarray(py).into_any().unbind())
}

/// Sort the whole file by `keys` (`(field, descending)` pairs) into `path`.
#[pyfunction]
#[pyo3(signature = (file, path, keys, *, strategy="auto", sorting_code=None, tmp_dir=None, budget=None, sync=true))]
#[allow(clippy::too_many_arguments)]
fn resort<'py>(
    py: Python<'py>,
    file: PyRef<'py, File>,
    path: PathBuf,
    keys: Vec<(String, bool)>,
    strategy: &str,
    sorting_code: Option<i16>,
    tmp_dir: Option<PathBuf>,
    budget: Option<Bound<'py, PyAny>>,
    sync: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let strategy = match strategy {
        "auto" => SortStrategy::Auto,
        "memory" | "in_memory" => SortStrategy::InMemory,
        "gather" => SortStrategy::Gather,
        "external" => SortStrategy::External,
        other => {
            return Err(PyValueError::new_err(format!(
                "strategy {other:?} is not \"auto\", \"memory\", \"gather\", or \"external\""
            )))
        }
    };
    let keys: Vec<SortKey> = keys
        .into_iter()
        .map(|(f, desc)| {
            if desc {
                SortKey::desc(f)
            } else {
                SortKey::asc(f)
            }
        })
        .collect();
    let mut opts = ResortOptions::new(self::budget(budget.as_ref())?);
    opts.strategy = strategy;
    opts.sorting_code = sorting_code;
    opts.tmp_dir = tmp_dir;
    let src = &file.inner;
    let report = with_sink(py, &path, sync, |sink| ops::resort(src, &keys, &opts, sink))?;
    let strategy = match report.strategy {
        SortStrategy::Auto => "auto",
        SortStrategy::InMemory => "memory",
        SortStrategy::Gather => "gather",
        SortStrategy::External => "external",
    };
    Ok(py_dict!(
        py,
        "already_sorted" => report.already_sorted,
        "strategy" => strategy,
        "runs" => report.runs,
        "spilled_bytes" => report.spilled_bytes,
    ))
}

/// `above + 1 + below` samples around `index[i]` of each trace, and a validity mask.
#[pyfunction]
fn slice_horizon(
    py: Python<'_>,
    file: PyRef<'_, File>,
    traces: PyReadonlyArray1<'_, i64>,
    index: PyReadonlyArray1<'_, i64>,
    above: usize,
    below: usize,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let src = &file.inner;
    let n = src.layout().n_traces;
    let raw = traces.as_slice()?;
    let rows = raw.len();
    let index = index.as_slice()?;
    let win = py
        .detach(|| {
            let list = validate_traces_as_u64(raw, n).map_err(TraceRunErr::Index)?;
            ops::slice_horizon(src, list, index, above, below).map_err(TraceRunErr::Core)
        })
        .map_err(|e| e.into_py(n))?;
    let data = samples_2d(py, win.samples, rows, win.width)?;
    let valid = numpy::ndarray::Array2::from_shape_vec((rows, win.width), win.valid)
        .map_err(|e| crate::SegyrsError::new_err(e.to_string()))?
        .into_pyarray(py)
        .into_any()
        .unbind();
    Ok((data, valid))
}

type RegularOut = (
    Py<PyAny>,
    Vec<usize>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
);

/// The dense grid of `traces` in RAM: `(samples, shape, mask, inlines, crosslines, offsets)`.
#[pyfunction]
#[pyo3(signature = (file, traces=None, fill=0.0, budget=None))]
fn to_regular(
    py: Python<'_>,
    file: PyRef<'_, File>,
    traces: Option<PyReadonlyArray1<'_, i64>>,
    fill: f64,
    budget: Option<Bound<'_, PyAny>>,
) -> PyResult<RegularOut> {
    let b = self::budget(budget.as_ref())?;
    let src = &file.inner;
    let reg = run_with_traces(py, src.layout().n_traces, traces.as_ref(), |list| {
        ops::to_regular(src, list, fill, b)
    })?;
    let ns = *reg.shape.last().unwrap_or(&0);
    let rows = if ns == 0 { 0 } else { reg.mask.len() };
    let samples = samples_2d(py, reg.samples, rows, ns)?;
    Ok((
        samples,
        reg.shape,
        reg.mask.into_pyarray(py).into_any().unbind(),
        reg.axes.inlines.into_pyarray(py).into_any().unbind(),
        reg.axes.crosslines.into_pyarray(py).into_any().unbind(),
        reg.axes.offsets.into_pyarray(py).into_any().unbind(),
    ))
}

/// The dense grid of `traces` streamed to `path`. Returns `(cells, filled)`.
#[pyfunction]
#[pyo3(signature = (file, path, traces=None, fill=0.0, *, budget=None, sync=true))]
fn to_regular_file(
    py: Python<'_>,
    file: PyRef<'_, File>,
    path: PathBuf,
    traces: Option<PyReadonlyArray1<'_, i64>>,
    fill: f64,
    budget: Option<Bound<'_, PyAny>>,
    sync: bool,
) -> PyResult<(u64, u64)> {
    let b = self::budget(budget.as_ref())?;
    let src = &file.inner;
    let report = run_with_traces_sink(
        py,
        src.layout().n_traces,
        traces.as_ref(),
        &path,
        sync,
        |list, sink| ops::to_regular_stream(src, list, fill, b, sink),
    )?;
    Ok((report.cells, report.filled))
}

/// Concatenate whole files into `path`. Returns the number of traces.
#[pyfunction]
#[pyo3(signature = (files, path, *, budget=None, sync=true))]
fn concat(
    py: Python<'_>,
    files: Vec<PyRef<'_, File>>,
    path: PathBuf,
    budget: Option<Bound<'_, PyAny>>,
    sync: bool,
) -> PyResult<u64> {
    let b = self::budget(budget.as_ref())?;
    let srcs: Vec<&segyrs::File<crate::interop::Source>> = files.iter().map(|f| &f.inner).collect();
    with_sink(py, &path, sync, |sink| ops::concat(&srcs, b, sink))
}

/// Statistics over `traces`, every sample, NaN and infinities counted apart.
#[pyfunction]
#[pyo3(signature = (file, traces=None))]
fn stats<'py>(
    py: Python<'py>,
    file: PyRef<'py, File>,
    traces: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let src = &file.inner;
    let s = run_with_traces(py, src.layout().n_traces, traces.as_ref(), |list| {
        ops::stats(src, list)
    })?;
    Ok(py_dict!(
        py,
        "count" => s.count,
        "nan" => s.nan,
        "infinite" => s.infinite,
        "min" => s.min,
        "max" => s.max,
        "mean" => s.mean,
        "std" => s.std(),
        "variance" => s.variance(),
        "rms" => s.rms(),
    ))
}

/// One RMS per trace over its finite samples.
#[pyfunction]
#[pyo3(signature = (file, traces=None))]
fn rms(
    py: Python<'_>,
    file: PyRef<'_, File>,
    traces: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<Py<PyAny>> {
    let src = &file.inner;
    let v = run_with_traces(py, src.layout().n_traces, traces.as_ref(), |list| {
        ops::rms(src, list)
    })?;
    Ok(v.into_pyarray(py).into_any().unbind())
}

/// `traces` with samples limited to `[lo, hi]`, written to `path`. Returns the
/// number of samples changed.
#[pyfunction]
#[pyo3(signature = (file, path, lo, hi, traces=None, *, budget=None, sync=true))]
#[allow(clippy::too_many_arguments)]
fn clip(
    py: Python<'_>,
    file: PyRef<'_, File>,
    path: PathBuf,
    lo: f64,
    hi: f64,
    traces: Option<PyReadonlyArray1<'_, i64>>,
    budget: Option<Bound<'_, PyAny>>,
    sync: bool,
) -> PyResult<u64> {
    let b = self::budget(budget.as_ref())?;
    let src = &file.inner;
    run_with_traces_sink(
        py,
        src.layout().n_traces,
        traces.as_ref(),
        &path,
        sync,
        |list, s| ops::clip(src, list, lo, hi, b, s),
    )
}
