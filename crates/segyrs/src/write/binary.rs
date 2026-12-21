//! Binary-header and textual-header building blocks for the writer.

use crate::ebcdic;
use crate::endian::{self, Endian};
use crate::error::{Error, Result};
use crate::file::Revision;
use crate::header::STANDARD_FIELDS;
use crate::text::TextEncoding;

use super::encode::reorder_word;

pub(crate) const TEXT_BYTES: usize = crate::file::TEXT_BYTES as usize;
pub(crate) const BIN_BYTES: usize = crate::file::BIN_BYTES as usize;
pub(crate) const TRACE_HEADER: usize = crate::file::TRACE_HEADER as usize;

// Offsets inside the 400-byte binary header (file byte minus 3201).
pub(crate) const INTERVAL: usize = 16;
pub(crate) const NS: usize = 20;
pub(crate) const FORMAT: usize = 24;
pub(crate) const EXT_NS: usize = 68;
pub(crate) const EXT_INTERVAL: usize = 72;
pub(crate) const SIGNATURE: usize = 96;
pub(crate) const REV_MAJOR: usize = 300;
pub(crate) const REV_MINOR: usize = 301;
pub(crate) const FIXED_LENGTH: usize = 302;
pub(crate) const EXT_TEXT: usize = 304;
pub(crate) const EXTRA_HEADERS: usize = 306;
pub(crate) const N_TRACES: usize = 312;
pub(crate) const FIRST_TRACE: usize = 320;

/// Multi-byte words of the rev 2.1 binary header, as `(start, width, count)`.
/// The endian signature at 96 is rewritten, not reordered.
const BINARY_WORD_RUNS: &[(usize, usize, usize)] = &[
    (0, 4, 3),
    (12, 2, 24),
    (60, 4, 3),
    (72, 8, 2),
    (88, 4, 2),
    (302, 2, 2),
    (306, 4, 1),
    (310, 2, 1),
    (312, 8, 2),
    (328, 4, 1),
];

pub(crate) fn revision_bytes(revision: Revision) -> (u8, u8) {
    match revision {
        Revision::Rev0 => (0, 0),
        Revision::Rev1 => (1, 0),
        Revision::Rev20 => (2, 0),
        Revision::Rev21 => (2, 1),
    }
}

/// Move every known binary-header word from one byte order to another.
/// Unassigned bytes are copied as they are.
pub(crate) fn reorder_binary(bin: &mut [u8], from: Endian, to: Endian) {
    if from == to {
        return;
    }
    let signed = endian::signature_in(bin, SIGNATURE).is_some();
    for &(start, width, count) in BINARY_WORD_RUNS {
        for i in 0..count {
            let off = start + i * width;
            reorder_word(&mut bin[off..off + width], from, to);
        }
    }
    if signed {
        put_signature(bin, to);
    }
}

pub(crate) fn put_signature(bin: &mut [u8], endian: Endian) {
    endian::put_u32(bin, SIGNATURE, 0x0102_0304, endian);
}

/// Move every standard trace-header word (the rev 1 / rev 2.1 field list) from
/// one byte order to another. Bytes outside that list are copied as they are.
pub(crate) fn reorder_trace_header(
    header: &mut [u8],
    words: &[(usize, usize)],
    from: Endian,
    to: Endian,
) {
    if from == to {
        return;
    }
    for &(off, width) in words {
        reorder_word(&mut header[off..off + width], from, to);
    }
}

pub(crate) fn standard_words() -> Vec<(usize, usize)> {
    STANDARD_FIELDS
        .iter()
        .map(|&(byte, dtype, _)| (usize::from(byte - 1), dtype.width()))
        .collect()
}

/// One 3200-byte textual block from up to 40 cards of up to 80 characters.
///
/// Each card is padded with spaces to 80 characters. Missing cards are blank.
/// EBCDIC uses code page 037. A character with no byte in the chosen encoding
/// is an error, not a silent `?`.
pub fn text_block(cards: &[&str], encoding: TextEncoding) -> Result<Vec<u8>> {
    if cards.len() > 40 {
        return Err(Error::Spec(format!(
            "a textual block holds 40 cards, got {}",
            cards.len()
        )));
    }
    let pad = encode_char(' ', encoding).expect("space encodes");
    let mut block = Vec::with_capacity(TEXT_BYTES);
    for (i, card) in cards.iter().enumerate() {
        let n = card.chars().count();
        if n > 80 {
            return Err(Error::Spec(format!(
                "textual card {} has {n} characters, the limit is 80",
                i + 1
            )));
        }
        for ch in card.chars() {
            block.push(encode_char(ch, encoding).ok_or_else(|| {
                Error::Spec(format!(
                    "textual card {}: {ch:?} has no {} byte",
                    i + 1,
                    encoding.as_str()
                ))
            })?);
        }
        block.extend(std::iter::repeat_n(pad, 80 - n));
    }
    block.resize(TEXT_BYTES, pad);
    Ok(block)
}

fn encode_char(ch: char, encoding: TextEncoding) -> Option<u8> {
    match encoding {
        TextEncoding::Ascii => u8::try_from(u32::from(ch)).ok().filter(|b| *b < 0x80),
        TextEncoding::Ebcdic => ebcdic::CP037
            .iter()
            .position(|&c| u32::from(c) == u32::from(ch))
            .map(|b| b as u8),
    }
}

/// The default textual header: cards `C 1` to `C40`, the revision on card 39
/// for rev 1 and later, and the end marker on card 40.
pub fn default_text(revision: Revision, encoding: TextEncoding) -> Vec<u8> {
    let mut cards: Vec<String> = (1..=40).map(|i| format!("C{i:2}")).collect();
    match revision {
        Revision::Rev0 => {}
        Revision::Rev1 => cards[38] = "C39 SEG Y REV1".into(),
        Revision::Rev20 => cards[38] = "C39 SEG-Y_REV2.0".into(),
        Revision::Rev21 => cards[38] = "C39 SEG-Y_REV2.1".into(),
    }
    cards[39] = if revision == Revision::Rev0 || revision == Revision::Rev1 {
        "C40 END EBCDIC".into()
    } else {
        "C40 END TEXTUAL HEADER".into()
    };
    let refs: Vec<&str> = cards.iter().map(String::as_str).collect();
    text_block(&refs, encoding).expect("default cards are plain ASCII")
}
