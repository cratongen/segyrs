/// Byte order of the binary header, trace headers, and samples.
///
/// Rev 2 stores the order in binary-header bytes 3297-3300. The constant
/// `0x01020304` is written in the file's own order, so the raw bytes are
/// `01 02 03 04` (big), `04 03 02 01` (little), or `02 01 04 03` (pairwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endian {
    Big,
    Little,
    /// Consecutive pairs of bytes are swapped relative to big-endian.
    Pair,
}

impl Endian {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Big => "big",
            Self::Little => "little",
            Self::Pair => "pairwise",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "big" | "be" | "msb" => Some(Self::Big),
            "little" | "le" | "lsb" => Some(Self::Little),
            "pairwise" | "pair" => Some(Self::Pair),
            _ => None,
        }
    }
}

impl std::fmt::Display for Endian {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Swap consecutive pairs of bytes in place. A trailing odd byte stays.
pub fn pair_swap(buf: &mut [u8]) {
    for pair in buf.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
}

/// Turn big-endian value bytes into `endian` order, or back, in place.
pub fn order_bytes(bytes: &mut [u8], endian: Endian) {
    match endian {
        Endian::Big => {}
        Endian::Little => bytes.reverse(),
        Endian::Pair => pair_swap(bytes),
    }
}

macro_rules! read_uint {
    ($($name:ident: $ty:ty, $n:literal);* $(;)?) => {$(
        pub fn $name(buf: &[u8], off: usize, endian: Endian) -> $ty {
            let mut b: [u8; $n] = buf[off..off + $n].try_into().unwrap();
            match endian {
                Endian::Big => <$ty>::from_be_bytes(b),
                Endian::Little => <$ty>::from_le_bytes(b),
                Endian::Pair => {
                    pair_swap(&mut b);
                    <$ty>::from_be_bytes(b)
                }
            }
        }
    )*};
}

read_uint!(u16_at: u16, 2; u32_at: u32, 4; u64_at: u64, 8);

pub fn i16_at(buf: &[u8], off: usize, endian: Endian) -> i16 {
    u16_at(buf, off, endian) as i16
}

pub fn i32_at(buf: &[u8], off: usize, endian: Endian) -> i32 {
    u32_at(buf, off, endian) as i32
}

pub fn i64_at(buf: &[u8], off: usize, endian: Endian) -> i64 {
    u64_at(buf, off, endian) as i64
}

pub fn f64_at(buf: &[u8], off: usize, endian: Endian) -> f64 {
    f64::from_bits(u64_at(buf, off, endian))
}

macro_rules! put_word {
    ($($name:ident: $ty:ty),* $(,)?) => {$(
        pub fn $name(buf: &mut [u8], off: usize, value: $ty, endian: Endian) {
            let mut b = value.to_be_bytes();
            order_bytes(&mut b, endian);
            buf[off..off + b.len()].copy_from_slice(&b);
        }
    )*};
}

put_word!(
    put_u16: u16,
    put_i16: i16,
    put_u32: u32,
    put_i32: i32,
    put_u64: u64,
    put_i64: i64,
    put_f64: f64,
);

/// Rev 2 byte-order signature at `off`. `None` means empty or not a known pattern.
pub fn signature_in(buf: &[u8], off: usize) -> Option<Endian> {
    match buf.get(off..off + 4)? {
        [1, 2, 3, 4] => Some(Endian::Big),
        [4, 3, 2, 1] => Some(Endian::Little),
        [2, 1, 4, 3] => Some(Endian::Pair),
        _ => None,
    }
}

/// Rev 2 byte-order signature. `None` means the field is empty or not a known pattern.
pub fn signature(buf: &[u8]) -> Option<Endian> {
    signature_in(buf, 3296)
}
