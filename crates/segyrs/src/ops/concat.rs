use crate::error::{Error, Result};
use crate::file::{File, ReadAt};
use crate::ops::{eof_err, invalid, stream_chunk_traces, Budget, OutputSpec, TraceSink};

/// `Error::FormatChange` unless every file has the first file's sample format,
/// sample interval, sample count, byte order, and trace-header length (X-35).
///
/// Nothing is cast. Two unlike files are an error, never a promoted dtype.
pub fn check_concat<R: ReadAt>(files: &[&File<R>]) -> Result<()> {
    let first = files
        .first()
        .ok_or_else(|| invalid("concat needs at least one file"))?;
    let key = |f: &File<R>| {
        let l = f.layout();
        (
            f.format(),
            l.sample_interval_us,
            l.n_samples,
            f.endian(),
            l.header_len(),
        )
    };
    let want = key(first);
    if files.iter().any(|f| key(f) != want) {
        return Err(Error::FormatChange);
    }
    Ok(())
}

/// Every trace of every file, in file order, into `sink` (X-35).
///
/// The textual and binary headers are the first file's. Trace bytes are copied
/// as they are on disk.
pub fn concat<R: ReadAt, S: TraceSink + Send>(
    files: &[&File<R>],
    budget: Budget,
    sink: &mut S,
) -> Result<u64> {
    check_concat(files)?;
    let mut spec = OutputSpec::from_file(files[0])?;
    let total: u64 = files.iter().map(|f| f.layout().n_traces).sum();
    spec.n_traces = Some(total);
    sink.begin(&spec)?;
    let stride = spec.trace_len();
    let hl = spec.trace_header_len;
    if stride > 0 && total > 0 {
        let max_per = stream_chunk_traces(budget, stride);
        let mut cur: Vec<u8> = Vec::new();
        let mut next: Vec<u8> = Vec::new();
        for file in files {
            let layout = file.layout();
            let n = layout.n_traces as usize;
            if n == 0 {
                continue;
            }
            let _ra = file.readahead();
            if let Some(all) = file.reader().as_bytes() {
                let start = usize::try_from(layout.data_start)
                    .map_err(|_| invalid("data offset does not fit"))?;
                let bytes = n
                    .checked_mul(stride)
                    .ok_or_else(|| invalid("trace data size overflows"))?;
                let end = start
                    .checked_add(bytes)
                    .ok_or_else(|| invalid("trace data range overflows"))?;
                let data = all.get(start..end).ok_or_else(eof_err)?;
                for block in data.chunks(max_per * stride) {
                    sink.write_block(block, stride, hl)?;
                }
                continue;
            }
            let per = max_per.min(n);
            let need_cur = per * stride;
            if cur.len() < need_cur {
                cur.resize(need_cur, 0);
            }
            let mut start = 0usize;
            let mut len = per;
            file.reader()
                .read_at(layout.trace_offset(0), &mut cur[..len * stride])?;
            if len >= n {
                sink.write_block(&cur[..len * stride], stride, hl)?;
                continue;
            }
            let need_next = per.min(n - len) * stride;
            if next.len() < need_next {
                next.resize(need_next, 0);
            }
            loop {
                let next_start = start + len;
                if next_start >= n {
                    sink.write_block(&cur[..len * stride], stride, hl)?;
                    break;
                }
                let next_len = per.min(n - next_start);
                let cur_slice = &cur[..len * stride];
                let next_slice = &mut next[..next_len * stride];
                let (wrote, read) = rayon::join(
                    || sink.write_block(cur_slice, stride, hl),
                    || {
                        file.reader()
                            .read_at(layout.trace_offset(next_start as u64), next_slice)
                    },
                );
                wrote?;
                read?;
                std::mem::swap(&mut cur, &mut next);
                start = next_start;
                len = next_len;
            }
        }
    }
    sink.finish()?;
    Ok(total)
}
