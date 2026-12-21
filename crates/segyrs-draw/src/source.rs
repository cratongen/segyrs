//! The open file as the renderer sees it: named dims, the core trace index,
//! and a decoder for a window of samples inside one trace.

use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use segyrs::{
    apply_scalar, decode_into, Endian, File, Gain, OpenOptions, ReadAt, SampleFormat, SamplesMut,
};

use crate::{Error, Result};

/// A named dimension of a drawable volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    Inline,
    Crossline,
    Offset,
    /// Trace sequence number, for files that are not a complete sorted grid.
    Trace,
    Time,
    Depth,
}

impl Dim {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inline => "inline",
            Self::Crossline => "crossline",
            Self::Offset => "offset",
            Self::Trace => "trace",
            Self::Time => "time",
            Self::Depth => "depth",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "inline" => Self::Inline,
            "crossline" => Self::Crossline,
            "offset" => Self::Offset,
            "trace" => Self::Trace,
            "time" => Self::Time,
            "depth" => Self::Depth,
            _ => return None,
        })
    }

    pub fn is_vertical(self) -> bool {
        matches!(self, Self::Time | Self::Depth)
    }
}

impl std::fmt::Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Read-only map of a file, or the whole file in memory when mapping is refused.
pub struct MapReader {
    backing: Backing,
}

enum Backing {
    Map(Mmap),
    Mem(Vec<u8>),
}

impl MapReader {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is opened read-only and segyrs never writes through
        // this map. Another process truncating the file while it is mapped is
        // outside what any reader can defend against; the core makes the same
        // assumption for its own map.
        let backing = match unsafe { Mmap::map(&file) } {
            Ok(map) => Backing::Map(map),
            Err(_) => {
                let mut data = Vec::new();
                std::io::Read::read_to_end(&mut &file, &mut data)?;
                Backing::Mem(data)
            }
        };
        Ok(Self { backing })
    }

    pub fn len(&self) -> u64 {
        self.bytes().len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.bytes().is_empty()
    }

    fn bytes(&self) -> &[u8] {
        match &self.backing {
            Backing::Map(map) => map,
            Backing::Mem(data) => data,
        }
    }
}

#[inline]
fn slice_at(data: &[u8], offset: u64, len: usize) -> segyrs::Result<&[u8]> {
    usize::try_from(offset)
        .ok()
        .and_then(|s| data.get(s..s.checked_add(len)?))
        .ok_or_else(|| {
            segyrs::Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "read past end of file",
            ))
        })
}

impl ReadAt for MapReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> segyrs::Result<()> {
        let src = slice_at(self.bytes(), offset, buf.len())?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(self.bytes())
    }
}

fn swap_pairs(bytes: &mut [u8]) {
    for pair in bytes.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
}

pub(crate) enum DecodeOut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl DecodeOut<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }
}

/// Where trace `t`'s samples live and how to turn them into display values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decoder {
    pub data_start: u64,
    pub stride: u64,
    pub header_len: u64,
    pub ns: usize,
    pub format: SampleFormat,
    pub endian: Endian,
    pub gain: Option<Gain>,
}

impl Decoder {
    /// Byte range in the file read for samples `s` of trace `t`.
    #[inline]
    pub fn byte_range(&self, t: u32, s: Range<usize>) -> Range<u64> {
        let w = self.format.width();
        let base = self.data_start + u64::from(t) * self.stride + self.header_len;
        let rel = s.start * w..s.end * w;
        if self.endian == Endian::Pair && w % 2 == 1 {
            let lo = rel.start & !1;
            let hi = if rel.end % 2 == 1 && rel.end < self.ns * w {
                rel.end + 1
            } else {
                rel.end
            };
            base + lo as u64..base + hi as u64
        } else {
            base + rel.start as u64..base + rel.end as u64
        }
    }

    /// Read samples `s` of trace `t` and decode them into `out`.
    ///
    /// Only those bytes are read, except for pairwise byte order with an odd
    /// sample width, where the read is widened to the enclosing byte pairs.
    pub fn read<R: ReadAt + ?Sized>(
        &self,
        reader: &R,
        t: u32,
        s: Range<usize>,
        buf: &mut Vec<u8>,
        out: DecodeOut<'_>,
    ) -> Result<()> {
        debug_assert_eq!(out.len(), s.len());
        if s.is_empty() {
            return Ok(());
        }
        let w = self.format.width();
        let base = self.data_start + u64::from(t) * self.stride + self.header_len;
        let rel = s.start * w..s.end * w;
        if self.endian == Endian::Pair && w % 2 == 1 {
            // Pairs are counted from the first sample byte. A last odd byte
            // has no partner and stays where it is, as in the core decoder.
            let lo = rel.start & !1;
            let hi = if rel.end % 2 == 1 && rel.end < self.ns * w {
                rel.end + 1
            } else {
                rel.end
            };
            buf.resize(hi - lo, 0);
            if let Some(all) = reader.as_bytes() {
                let src = slice_at(all, base + lo as u64, hi - lo)?;
                buf.copy_from_slice(src);
            } else {
                reader.read_at(base + lo as u64, buf)?;
            }
            swap_pairs(buf);
            let skip = rel.start - lo;
            decode(
                &buf[skip..skip + rel.len()],
                self.format,
                Endian::Big,
                self.gain,
                out,
            )
        } else if let Some(all) = reader.as_bytes() {
            let src = slice_at(all, base + rel.start as u64, rel.len())?;
            decode(src, self.format, self.endian, self.gain, out)
        } else {
            buf.resize(rel.len(), 0);
            reader.read_at(base + rel.start as u64, buf)?;
            decode(buf, self.format, self.endian, self.gain, out)
        }
    }
}

/// Decode raw sample bytes via `segyrs::decode_into` to display (`f32`) or
/// exact readout (`f64`) values.
pub(crate) fn decode(
    bytes: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    out: DecodeOut<'_>,
) -> Result<()> {
    if format == SampleFormat::FixedGain && gain.is_none() {
        return Err(Error::Core(segyrs::Error::Format4NeedsGain));
    }
    const CHUNK: usize = 256;
    let w = format.width();
    macro_rules! via {
        ($var:ident, $ty:ty, $out:expr) => {{
            let mut tmp = [<$ty>::default(); CHUNK];
            match $out {
                DecodeOut::F32(dst) => {
                    for (bchunk, dchunk) in bytes.chunks(CHUNK * w).zip(dst.chunks_mut(CHUNK)) {
                        let n = dchunk.len();
                        decode_into(
                            bchunk,
                            format,
                            endian,
                            gain,
                            SamplesMut::$var(&mut tmp[..n]),
                        );
                        for (o, &v) in dchunk.iter_mut().zip(&tmp[..n]) {
                            *o = v as f32;
                        }
                    }
                }
                DecodeOut::F64(dst) => {
                    for (bchunk, dchunk) in bytes.chunks(CHUNK * w).zip(dst.chunks_mut(CHUNK)) {
                        let n = dchunk.len();
                        decode_into(
                            bchunk,
                            format,
                            endian,
                            gain,
                            SamplesMut::$var(&mut tmp[..n]),
                        );
                        for (o, &v) in dchunk.iter_mut().zip(&tmp[..n]) {
                            *o = v as f64;
                        }
                    }
                }
            }
        }};
    }
    match (format, out) {
        (SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32, DecodeOut::F32(dst)) => {
            decode_into(bytes, format, endian, gain, SamplesMut::F32(dst));
        }
        (SampleFormat::IeeeFloat64 | SampleFormat::FixedGain, DecodeOut::F64(dst)) => {
            decode_into(bytes, format, endian, gain, SamplesMut::F64(dst));
        }
        (SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32, DecodeOut::F64(dst)) => {
            let mut tmp = [0f32; CHUNK];
            for (bchunk, dchunk) in bytes.chunks(CHUNK * w).zip(dst.chunks_mut(CHUNK)) {
                let n = dchunk.len();
                decode_into(bchunk, format, endian, gain, SamplesMut::F32(&mut tmp[..n]));
                for (o, &v) in dchunk.iter_mut().zip(&tmp[..n]) {
                    *o = f64::from(v);
                }
            }
        }
        (SampleFormat::IeeeFloat64 | SampleFormat::FixedGain, DecodeOut::F32(dst)) => {
            let mut tmp = [0f64; CHUNK];
            for (bchunk, dchunk) in bytes.chunks(CHUNK * w).zip(dst.chunks_mut(CHUNK)) {
                let n = dchunk.len();
                decode_into(bchunk, format, endian, gain, SamplesMut::F64(&mut tmp[..n]));
                for (o, &v) in dchunk.iter_mut().zip(&tmp[..n]) {
                    *o = v as f32;
                }
            }
        }
        (SampleFormat::Int32 | SampleFormat::Int24, out) => via!(I32, i32, out),
        (SampleFormat::Uint32 | SampleFormat::Uint24, out) => via!(U32, u32, out),
        (SampleFormat::Int16, out) => via!(I16, i16, out),
        (SampleFormat::Uint16, out) => via!(U16, u16, out),
        (SampleFormat::Int64, out) => via!(I64, i64, out),
        (SampleFormat::Uint64, out) => via!(U64, u64, out),
        (SampleFormat::Int8, out) => via!(I8, i8, out),
        (SampleFormat::Uint8, out) => via!(U8, u8, out),
    }
    Ok(())
}

/// Compute O(1) C-order trace strides `[inline, crossline, offset]` for a
/// verified complete sorted grid whose `g.axes` spans all `h_dims` horizontal dims.
fn compute_grid_strides(g: &segyrs::Geometry, h_dims: usize, n: usize) -> Option<[usize; 3]> {
    if !g.kind.is_grid() || g.axes.len() != h_dims || n > u32::MAX as usize {
        return None;
    }
    let mut strides = [0usize; 3];
    let mut seen = [false; 3];
    let mut stride = 1usize;
    for &ax in g.axes.iter().rev() {
        let (slot, len) = match ax {
            segyrs::Axis::Inline => (0, g.inlines.len()),
            segyrs::Axis::Crossline => (1, g.crosslines.len()),
            segyrs::Axis::Offset => (2, g.offsets.len()),
        };
        if slot >= h_dims || seen[slot] || len == 0 {
            return None;
        }
        seen[slot] = true;
        strides[slot] = stride;
        stride = stride.checked_mul(len)?;
    }
    if stride != n || !seen[..h_dims].iter().all(|&s| s) {
        return None;
    }
    Some(strides)
}

/// Whatever owns the core [`File`] a [`Source`] draws from: a `Box`, an
/// `Arc`, or a handle another library already holds (the Python `File`).
pub type FileOwner<R> = Arc<dyn Deref<Target = File<R>> + Send + Sync>;

/// A SEG-Y file opened for drawing.
///
/// The trace headers are scanned once, by the core [`File`], and the core
/// trace index is shared with it: [`Source::from_file`] draws from a `File`
/// someone else opened without scanning again. No sample byte is read until a
/// plane is requested.
pub struct Source<R: ReadAt + 'static = MapReader> {
    file: FileOwner<R>,
    pub(crate) dims: Vec<Dim>,
    /// Coordinate of every position along each dim, in drawing units
    /// (line numbers, offsets, trace numbers, milliseconds).
    pub(crate) coords: Vec<Arc<[f64]>>,
    pub(crate) decoder: Decoder,
    /// O(1) trace strides `[inline, crossline, offset]` for complete sorted grids.
    grid_strides: Option<[usize; 3]>,
    delay_us: i64,
    interval_us: i64,
}

impl Source<MapReader> {
    /// Map `path` and scan its headers.
    pub fn open(path: impl AsRef<Path>, options: &OpenOptions) -> Result<Self> {
        let reader = MapReader::open(path.as_ref()).map_err(segyrs::Error::Io)?;
        let len = reader.len();
        Self::from_reader(reader, len, options)
    }
}

impl<R: ReadAt + 'static> Source<R> {
    /// Use any [`ReadAt`] as the byte source (memory, object store, a read counter).
    pub fn from_reader(reader: R, len: u64, options: &OpenOptions) -> Result<Self> {
        Self::from_file(Box::new(File::from_reader(reader, len, options)?))
    }

    /// Draw from a core [`File`] that is already open, through any owner
    /// (`Box<File<R>>`, `Arc<File<R>>`, a binding's handle). Its header
    /// columns and trace index are reused; nothing is read here except trace
    /// 0's header for the recording delay.
    pub fn from_file(file: impl Deref<Target = File<R>> + Send + Sync + 'static) -> Result<Self> {
        let file: FileOwner<R> = Arc::new(file);
        let layout = file.layout();
        let decoder = Decoder {
            data_start: layout.data_start,
            stride: file.stride(),
            header_len: 240 * (1 + u64::from(layout.extra_trace_header_blocks)),
            ns: layout.n_samples as usize,
            format: file.format(),
            endian: file.endian(),
            gain: file.gain(),
        };
        let (delay_us, interval_us) = vertical_axis(&*file)?;
        // Planes are cut by the grid labels: an assumed grid must hold for every trace.
        file.verify_geometry()?;
        let g = file.geometry();
        let n = layout.n_traces as usize;
        let (mut dims, mut coords, grid_strides) = if g.kind.is_grid() {
            let mut axes: Vec<(Dim, &[i32])> =
                vec![(Dim::Inline, &g.inlines), (Dim::Crossline, &g.crosslines)];
            if g.offsets.len() > 1 && g.inlines.len() * g.crosslines.len() != n {
                axes.push((Dim::Offset, &g.offsets));
            }
            let cells: usize = axes.iter().map(|(_, l)| l.len()).product();
            if cells != n {
                return Err(Error::Geometry(format!(
                    "grid of {cells} cells for {n} traces"
                )));
            }
            let strides = compute_grid_strides(g, axes.len(), n);
            if strides.is_none() {
                // Build the core index now, on rayon, so the first plane does not pay for it.
                file.trace_index();
            }
            (
                axes.iter().map(|(d, _)| *d).collect(),
                axes.iter()
                    .map(|(_, l)| l.iter().map(|v| f64::from(*v)).collect())
                    .collect(),
                strides,
            )
        } else {
            (
                vec![Dim::Trace],
                vec![(0..n).map(|t| t as f64).collect()],
                None,
            )
        };
        dims.push(Dim::Time);
        coords.push(
            (0..decoder.ns)
                .map(|i| (delay_us + i as i64 * interval_us) as f64 / 1000.0)
                .collect(),
        );
        Ok(Self {
            file,
            dims,
            coords,
            decoder,
            grid_strides,
            delay_us,
            interval_us,
        })
    }

    /// Name the vertical dim `depth` instead of `time` (roadmap decision 2).
    pub fn depth(mut self, depth: bool) -> Self {
        if let Some(last) = self.dims.last_mut() {
            *last = if depth { Dim::Depth } else { Dim::Time };
        }
        self
    }

    /// The core file: layout, geometry, and header columns.
    pub fn file(&self) -> &File<R> {
        &self.file
    }

    /// The byte source sample windows are read from (the core file's reader).
    pub(crate) fn reader(&self) -> &R {
        self.file.reader()
    }

    /// Dims in order: grid axes (or `trace`), then the vertical dim.
    pub fn dims(&self) -> &[Dim] {
        &self.dims
    }

    pub fn shape(&self) -> Vec<usize> {
        self.coords.iter().map(|c| c.len()).collect()
    }

    pub fn len_of(&self, dim: Dim) -> Option<usize> {
        self.axis_of(dim).map(|k| self.coords[k].len())
    }

    /// Coordinate values along `dim`: line numbers, offsets, trace numbers,
    /// or milliseconds (delay plus index times the header sample interval).
    pub fn coords(&self, dim: Dim) -> Option<&[f64]> {
        self.axis_of(dim).map(|k| &*self.coords[k])
    }

    /// Recording delay of trace 0 in microseconds, after the time scalar.
    pub fn delay_us(&self) -> i64 {
        self.delay_us
    }

    pub fn interval_us(&self) -> i64 {
        self.interval_us
    }

    pub(crate) fn axis_of(&self, dim: Dim) -> Option<usize> {
        self.dims.iter().position(|d| *d == dim)
    }

    /// Live mask from trace identification code 2 (dead). Off by default
    /// (roadmap decision 7); pass it as `PlaneSpec::live` to use it.
    pub fn trace_id_mask(&self) -> Arc<[bool]> {
        self.file.trace_id().iter().map(|id| *id != 2).collect()
    }

    /// Trace at horizontal positions `pos` (one per horizontal dim, in order),
    /// or `u32::MAX` for an empty slot. A complete sorted grid resolves in O(1)
    /// via its axis strides; otherwise falls back to the core's `(inline, crossline)`
    /// index.
    #[inline]
    pub(crate) fn trace_at(&self, pos: &[usize]) -> u32 {
        if let Some(strides) = self.grid_strides {
            let mut t = pos[0] * strides[0] + pos[1] * strides[1];
            if let Some(&k) = pos.get(2) {
                t += k * strides[2];
            }
            return t as u32;
        }
        if self.dims[0] == Dim::Trace {
            return pos[0] as u32;
        }
        let g = self.file.geometry();
        let Some(hits) = self
            .file
            .trace_index()
            .get(g.inlines[pos[0]], g.crosslines[pos[1]])
        else {
            return u32::MAX;
        };
        match pos.get(2) {
            None => hits.first().copied().unwrap_or(u32::MAX),
            Some(&k) => {
                let want = g.offsets[k];
                hits.iter()
                    .copied()
                    .find(|&t| self.file.offset()[t as usize] == want)
                    .unwrap_or(u32::MAX)
            }
        }
    }

    fn vertical(&self) -> Dim {
        self.dims.last().copied().unwrap_or(Dim::Time)
    }

    /// Exact file value of one sample, for a cursor readout of formats that
    /// f32 cannot hold. Reads one sample.
    pub fn sample_f64(&self, trace: u32, sample: usize) -> Result<f64> {
        let n = self.file.layout().n_traces;
        if u64::from(trace) >= n {
            return Err(Error::Index {
                dim: Dim::Trace,
                index: trace as usize,
                len: n as usize,
            });
        }
        if sample >= self.decoder.ns {
            return Err(Error::Index {
                dim: self.vertical(),
                index: sample,
                len: self.decoder.ns,
            });
        }
        let mut out = [0f64];
        self.decoder.read(
            self.reader(),
            trace,
            sample..sample + 1,
            &mut Vec::new(),
            DecodeOut::F64(&mut out),
        )?;
        Ok(out[0])
    }
}

/// Delay and interval of the vertical axis, in microseconds.
///
/// The delay is trace 0's recording delay (bytes 109-110, milliseconds) with
/// the time scalar (bytes 215-216) applied when it is not zero. The interval
/// is the binary-header interval the core resolved.
fn vertical_axis<R: ReadAt>(file: &File<R>) -> Result<(i64, i64)> {
    let interval = i64::from(file.layout().sample_interval_us);
    if file.layout().n_traces == 0 {
        return Ok((0, interval));
    }
    let h = file.header_bytes(0)?;
    let word = |off: usize| {
        let b = [h[off], h[off + 1]];
        if file.endian() == Endian::Big {
            i16::from_be_bytes(b)
        } else {
            i16::from_le_bytes(b)
        }
    };
    let ms = apply_scalar(i32::from(word(108)), word(214));
    Ok(((ms * 1000.0).round() as i64, interval))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(Vec<u8>);

    impl ReadAt for Mem {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> segyrs::Result<()> {
            let s = offset as usize;
            buf.copy_from_slice(&self.0[s..s + buf.len()]);
            Ok(())
        }
    }

    /// Pairwise order with an odd sample width: every window, at every odd or
    /// even byte start, decodes like the whole trace does.
    #[test]
    fn pairwise_odd_width_windows_match_whole_trace() {
        for (format, w) in [(SampleFormat::Int8, 1usize), (SampleFormat::Int24, 3)] {
            let ns = 7usize;
            let step = if w == 1 { 20 } else { 100_000 };
            let want: Vec<f32> = (0..ns as i32).map(|i| ((i - 3) * step) as f32).collect();
            let mut body = Vec::new();
            for v in &want {
                body.extend_from_slice(&(*v as i32).to_be_bytes()[4 - w..]);
            }
            swap_pairs(&mut body);
            let mut file = vec![0u8; 240];
            file.extend(body);
            let d = Decoder {
                data_start: 0,
                stride: 240 + (ns * w) as u64,
                header_len: 240,
                ns,
                format,
                endian: Endian::Pair,
                gain: None,
            };
            let reader = Mem(file);
            let mut buf = Vec::new();
            for a in 0..ns {
                for b in a + 1..=ns {
                    let mut out = vec![0f32; b - a];
                    d.read(&reader, 0, a..b, &mut buf, DecodeOut::F32(&mut out))
                        .unwrap();
                    assert_eq!(out, want[a..b], "{format:?} window {a}..{b}");
                }
            }
        }
    }

    #[test]
    fn fixed_gain_follows_the_convention() {
        // gain byte 3, magnitude 5, negative.
        let raw = [0u8, 3, 0x80, 5];
        let mut out = [0f32];
        for (gain, want) in [(Gain::Rev0, -40.0), (Gain::Rev2, -0.625)] {
            decode(
                &raw,
                SampleFormat::FixedGain,
                Endian::Big,
                Some(gain),
                DecodeOut::F32(&mut out),
            )
            .unwrap();
            assert_eq!(out[0], want);
        }
    }

    #[test]
    fn stack_chunked_decode_spans_multiple_chunks() {
        let n = 600usize;
        let want: Vec<i16> = (0..n).map(|i| (i as i16).wrapping_mul(37) - 9000).collect();
        let mut bytes = Vec::with_capacity(n * 2);
        for &v in &want {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mut out32 = vec![0f32; n];
        decode(
            &bytes,
            SampleFormat::Int16,
            Endian::Big,
            None,
            DecodeOut::F32(&mut out32),
        )
        .unwrap();
        let mut out64 = vec![0f64; n];
        decode(
            &bytes,
            SampleFormat::Int16,
            Endian::Big,
            None,
            DecodeOut::F64(&mut out64),
        )
        .unwrap();
        for i in 0..n {
            assert_eq!(out32[i], f32::from(want[i]));
            assert_eq!(out64[i], f64::from(want[i]));
        }
    }

    #[test]
    fn grid_strides_match_all_2d_and_3d_axis_permutations() {
        use segyrs::{Axis, Geometry, GeometryKind};

        let make_geom = |axes: Vec<Axis>, nil: usize, nxl: usize, noff: usize| Geometry {
            kind: match axes[0] {
                Axis::Inline => GeometryKind::InlineMajor,
                Axis::Crossline => GeometryKind::CrosslineMajor,
                Axis::Offset => GeometryKind::OffsetMajor,
            },
            inline_byte: 189,
            crossline_byte: 193,
            offset_byte: 37,
            inlines: (0..nil as i32).collect(),
            crosslines: (0..nxl as i32).collect(),
            offsets: (0..noff as i32).collect(),
            axes,
            duplicate: None,
            missing_pairs: Vec::new(),
        };

        // 2D permutations
        for (axes, want) in [
            (vec![Axis::Inline, Axis::Crossline], [7, 1, 0]),
            (vec![Axis::Crossline, Axis::Inline], [1, 5, 0]),
        ] {
            let g = make_geom(axes, 5, 7, 1);
            assert_eq!(compute_grid_strides(&g, 2, 35), Some(want));
        }

        // All 6 3D permutations
        let (nil, nxl, noff) = (3usize, 4usize, 5usize);
        let perms = [
            ([Axis::Inline, Axis::Crossline, Axis::Offset], [20, 5, 1]),
            ([Axis::Inline, Axis::Offset, Axis::Crossline], [20, 1, 4]),
            ([Axis::Crossline, Axis::Inline, Axis::Offset], [5, 15, 1]),
            ([Axis::Crossline, Axis::Offset, Axis::Inline], [1, 15, 3]),
            ([Axis::Offset, Axis::Inline, Axis::Crossline], [4, 1, 12]),
            ([Axis::Offset, Axis::Crossline, Axis::Inline], [1, 3, 12]),
        ];
        for (axes, want) in perms {
            let g = make_geom(axes.to_vec(), nil, nxl, noff);
            assert_eq!(compute_grid_strides(&g, 3, nil * nxl * noff), Some(want));
        }
    }
}
