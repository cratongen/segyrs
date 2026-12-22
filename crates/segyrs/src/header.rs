use std::io;

use crate::error::{Error, Result};

/// Width and signedness of one trace-header field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderDtype {
    I8,
    I16,
    I32,
    I64,
    U16,
    U32,
    F64,
}

impl HeaderDtype {
    pub fn width(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// One trace-header field. `byte` is the SEG-Y number, starting at 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeaderField {
    pub byte: u16,
    pub dtype: HeaderDtype,
    pub name: Option<String>,
}

impl HeaderField {
    pub fn new(byte: u16, dtype: HeaderDtype, name: impl Into<String>) -> Self {
        Self {
            byte,
            dtype,
            name: Some(name.into()),
        }
    }
}

/// The fields a columnar scan reads.
#[derive(Clone, Debug)]
pub struct HeaderSpec {
    pub fields: Vec<HeaderField>,
}

pub(crate) const STANDARD_FIELDS: &[(u16, HeaderDtype, &str)] = &[
    (1, HeaderDtype::I32, "trace_seq_line"),
    (5, HeaderDtype::I32, "trace_seq_file"),
    (9, HeaderDtype::I32, "field_record"),
    (13, HeaderDtype::I32, "trace_in_record"),
    (17, HeaderDtype::I32, "source_point"),
    (21, HeaderDtype::I32, "cdp"),
    (25, HeaderDtype::I32, "trace_in_cdp"),
    (29, HeaderDtype::I16, "trace_id"),
    (31, HeaderDtype::I16, "n_summed_v"),
    (33, HeaderDtype::I16, "n_summed_h"),
    (35, HeaderDtype::I16, "data_use"),
    (37, HeaderDtype::I32, "offset"),
    (41, HeaderDtype::I32, "group_elev"),
    (45, HeaderDtype::I32, "source_elev"),
    (49, HeaderDtype::I32, "source_depth"),
    (53, HeaderDtype::I32, "group_datum"),
    (57, HeaderDtype::I32, "source_datum"),
    (61, HeaderDtype::I32, "water_depth_source"),
    (65, HeaderDtype::I32, "water_depth_group"),
    (69, HeaderDtype::I16, "scalel"),
    (71, HeaderDtype::I16, "scalco"),
    (73, HeaderDtype::I32, "source_x"),
    (77, HeaderDtype::I32, "source_y"),
    (81, HeaderDtype::I32, "group_x"),
    (85, HeaderDtype::I32, "group_y"),
    (89, HeaderDtype::I16, "coord_units"),
    (91, HeaderDtype::I16, "weathering_vel"),
    (93, HeaderDtype::I16, "subweathering_vel"),
    (95, HeaderDtype::I16, "uphole_source"),
    (97, HeaderDtype::I16, "uphole_group"),
    (99, HeaderDtype::I16, "source_static"),
    (101, HeaderDtype::I16, "group_static"),
    (103, HeaderDtype::I16, "total_static"),
    (105, HeaderDtype::I16, "lag_a"),
    (107, HeaderDtype::I16, "lag_b"),
    (109, HeaderDtype::I16, "delay"),
    (111, HeaderDtype::I16, "mute_start"),
    (113, HeaderDtype::I16, "mute_end"),
    (115, HeaderDtype::U16, "ns"),
    (117, HeaderDtype::U16, "sample_interval"),
    (119, HeaderDtype::I16, "gain_type"),
    (121, HeaderDtype::I16, "gain_constant"),
    (123, HeaderDtype::I16, "gain_initial"),
    (125, HeaderDtype::I16, "correlated"),
    (127, HeaderDtype::I16, "sweep_start"),
    (129, HeaderDtype::I16, "sweep_end"),
    (131, HeaderDtype::I16, "sweep_length"),
    (133, HeaderDtype::I16, "sweep_type"),
    (135, HeaderDtype::I16, "sweep_taper_start"),
    (137, HeaderDtype::I16, "sweep_taper_end"),
    (139, HeaderDtype::I16, "taper_type"),
    (141, HeaderDtype::I16, "alias_freq"),
    (143, HeaderDtype::I16, "alias_slope"),
    (145, HeaderDtype::I16, "notch_freq"),
    (147, HeaderDtype::I16, "notch_slope"),
    (149, HeaderDtype::I16, "low_cut"),
    (151, HeaderDtype::I16, "high_cut"),
    (153, HeaderDtype::I16, "low_cut_slope"),
    (155, HeaderDtype::I16, "high_cut_slope"),
    (157, HeaderDtype::I16, "year"),
    (159, HeaderDtype::I16, "day"),
    (161, HeaderDtype::I16, "hour"),
    (163, HeaderDtype::I16, "minute"),
    (165, HeaderDtype::I16, "second"),
    (167, HeaderDtype::I16, "time_basis"),
    (169, HeaderDtype::I16, "trace_weight"),
    (171, HeaderDtype::I16, "geophone_roll"),
    (173, HeaderDtype::I16, "geophone_first"),
    (175, HeaderDtype::I16, "geophone_last"),
    (177, HeaderDtype::I16, "gap"),
    (179, HeaderDtype::I16, "over_travel"),
    (181, HeaderDtype::I32, "cdp_x"),
    (185, HeaderDtype::I32, "cdp_y"),
    (189, HeaderDtype::I32, "inline"),
    (193, HeaderDtype::I32, "crossline"),
    (197, HeaderDtype::I32, "shotpoint"),
    (201, HeaderDtype::I16, "shotpoint_scalar"),
    (203, HeaderDtype::I16, "trace_unit"),
    (205, HeaderDtype::I32, "transduction_mant"),
    (209, HeaderDtype::I16, "transduction_exp"),
    (211, HeaderDtype::I16, "transduction_unit"),
    (213, HeaderDtype::I16, "device_id"),
    (215, HeaderDtype::I16, "time_scalar"),
    (217, HeaderDtype::I16, "source_orient"),
    (225, HeaderDtype::I32, "source_meas_mant"),
    (229, HeaderDtype::I16, "source_meas_exp"),
    (231, HeaderDtype::I16, "source_meas_unit"),
];

impl HeaderSpec {
    /// Rev 0 / rev 1 trace header, plus the rev 2.1 names at the same bytes.
    ///
    /// Inline is byte 189 and crossline is byte 193, both `I32`. A caller can
    /// replace any field, including one wider than the standard word.
    pub fn standard() -> Self {
        Self {
            fields: STANDARD_FIELDS
                .iter()
                .map(|&(byte, dtype, name)| HeaderField::new(byte, dtype, name))
                .collect(),
        }
    }
}

/// One column after [`HeaderColumns::into_columns`] moves it out.
#[derive(Clone, Debug)]
pub struct NamedColumn {
    pub name: String,
    pub byte: u16,
    pub dtype: HeaderDtype,
    pub values: ColumnValues,
}

#[derive(Clone, Debug)]
pub enum ColumnValues {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    F64(Vec<f64>),
}

impl ColumnValues {
    pub(crate) fn len(&self) -> usize {
        macro_rules! col_len {
            ($($v:ident),*) => {
                match self {
                    $(Self::$v(c) => c.len(),)*
                }
            };
        }
        col_len!(I8, I16, I32, I64, U16, U32, F64)
    }

    #[allow(dead_code)]
    pub(crate) fn f64_at(&self, i: usize) -> f64 {
        match self {
            Self::I8(v) => f64::from(v[i]),
            Self::I16(v) => f64::from(v[i]),
            Self::I32(v) => f64::from(v[i]),
            Self::I64(v) => v[i] as f64,
            Self::U16(v) => f64::from(v[i]),
            Self::U32(v) => f64::from(v[i]),
            Self::F64(v) => v[i],
        }
    }

    /// Order-preserving u64 key: comparing keys compares the values.
    #[allow(dead_code)]
    pub(crate) fn key_at(&self, i: usize) -> u64 {
        const SIGN: u64 = 1 << 63;
        match self {
            Self::I8(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I16(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I32(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I64(v) => (v[i] as u64) ^ SIGN,
            Self::U16(v) => u64::from(v[i]),
            Self::U32(v) => u64::from(v[i]),
            Self::F64(v) => {
                let bits = v[i].to_bits();
                if bits & SIGN != 0 {
                    !bits
                } else {
                    bits | SIGN
                }
            }
        }
    }
}

/// One decoded value, before it is stored in a column.
#[derive(Clone, Copy, Debug)]
pub enum FieldValue {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U16(u16),
    U32(u32),
    F64(f64),
}

/// Columnar trace headers. Each column has one entry per trace.
#[derive(Clone, Debug)]
pub struct HeaderColumns {
    fields: Vec<HeaderField>,
    cols: Vec<ColumnValues>,
}

macro_rules! typed_col {
    ($($name:ident => $var:ident($ty:ty)),* $(,)?) => {$(
        pub fn $name(&self, name: &str) -> Result<&[$ty]> {
            match self.column(name)? {
                ColumnValues::$var(v) => Ok(v),
                _ => Err(type_error(name, stringify!($ty))),
            }
        }
    )*};
}

impl HeaderColumns {
    pub fn from_values(fields: Vec<HeaderField>, rows: Vec<Vec<FieldValue>>) -> Result<Self> {
        let n = rows.len();
        let mut cols = Vec::with_capacity(fields.len());
        for (c, field) in fields.iter().enumerate() {
            cols.push(empty_column(field.dtype, n));
            for (row_i, row) in rows.iter().enumerate() {
                push_value(&mut cols[c], row[c], row_i, field)?;
            }
        }
        Ok(Self { fields, cols })
    }

    /// Columns already filled by a scan, one per field, in field order.
    pub fn from_columns(fields: Vec<HeaderField>, cols: Vec<ColumnValues>) -> Result<Self> {
        if fields.len() != cols.len() {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} fields but {} columns", fields.len(), cols.len()),
            )));
        }
        Ok(Self { fields, cols })
    }

    pub fn len(&self) -> usize {
        self.cols.first().map(ColumnValues::len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    typed_col!(
        i32 => I32(i32),
        i16 => I16(i16),
        u16 => U16(u16),
        i64 => I64(i64),
        u32 => U32(u32),
        f64 => F64(f64),
    );

    pub fn fields(&self) -> &[HeaderField] {
        &self.fields
    }

    /// Hands each column's buffer to the caller. The allocation is the one the scan filled.
    pub fn into_columns(self) -> Vec<NamedColumn> {
        self.fields
            .into_iter()
            .zip(self.cols)
            .map(|(field, values)| NamedColumn {
                name: field.name.unwrap_or_default(),
                byte: field.byte,
                dtype: field.dtype,
                values,
            })
            .collect()
    }

    pub(crate) fn column(&self, name: &str) -> Result<&ColumnValues> {
        let idx = self
            .fields
            .iter()
            .position(|field| field.name.as_deref() == Some(name))
            .ok_or_else(|| {
                Error::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("no header field named {name}"),
                ))
            })?;
        Ok(&self.cols[idx])
    }
}

fn empty_column(dtype: HeaderDtype, n: usize) -> ColumnValues {
    macro_rules! mk {
        ($($v:ident),*) => {
            match dtype {
                $(HeaderDtype::$v => ColumnValues::$v(Vec::with_capacity(n)),)*
            }
        };
    }
    mk!(I8, I16, I32, I64, U16, U32, F64)
}

fn push_value(
    col: &mut ColumnValues,
    value: FieldValue,
    row: usize,
    field: &HeaderField,
) -> Result<()> {
    macro_rules! push {
        ($($v:ident),*) => {
            match (col, value) {
                $((ColumnValues::$v(c), FieldValue::$v(x)) => {
                    c.push(x);
                    return Ok(());
                })*
                _ => {}
            }
        };
    }
    push!(I8, I16, I32, I64, U16, U32, F64);
    Err(Error::Io(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "header field {} row {row} does not match its dtype",
            field.name.as_deref().unwrap_or("(unnamed)")
        ),
    )))
}

fn type_error(name: &str, want: &str) -> Error {
    Error::Io(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("header field {name} is not {want}"),
    ))
}
