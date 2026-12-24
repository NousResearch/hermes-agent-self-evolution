//! Pure-Rust gzip member decoding and deterministic gzip encoding.
//!
//! The decoder mirrors `zlib.decompressobj(31).decompress(payload, cap)` for
//! the observable flags used by the transfer envelope: `eof`,
//! `unconsumed_tail`, and `unused_data`, including single-member framing,
//! trailer validation, output caps, and an independent hard decompression
//! ceiling. The encoder emits stored blocks at level 0 and fixed-Huffman
//! literal blocks at higher levels.

use crate::{FactoryError, Result};

/// Independent hard ceiling on decompressed output.
///
/// The ceiling is always enforced, including when callers pass `None` or a
/// zero output cap.
pub const HARD_MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Incremental CRC-32 using the reflected IEEE polynomial.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Observable result of feeding one gzip payload to a fresh decompressor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InflateOutcome {
    /// Decompressed bytes produced before completion, cap, or error.
    pub output: Vec<u8>,
    /// Whether a complete member (including its trailer) was consumed.
    pub eof: bool,
    /// Compressed input left unconsumed by the output limit or a pause.
    pub unconsumed_tail: Vec<u8>,
    /// Bytes after the first complete gzip member.
    pub unused_data: Vec<u8>,
    /// Set when zlib would raise `zlib.error` rather than return partial data.
    pub error: Option<String>,
}

/// Decompress one gzip member with an optional caller output cap.
///
/// A `None` or zero cap leaves only [`HARD_MAX_DECOMPRESSED_BYTES`] in force;
/// no caller value can disable the hard ceiling.
pub fn inflate_gzip(payload: &[u8], max_length: Option<usize>) -> InflateOutcome {
    inflate_gzip_with_hard_limit(payload, max_length, HARD_MAX_DECOMPRESSED_BYTES)
}

/// Decompress one complete gzip member and report how many input bytes it used.
///
/// Unlike [`inflate_gzip`], this does not copy any trailing input into
/// `unused_data`, so concatenated-member callers can advance an offset and
/// decode a stream in linear time.
pub fn inflate_gzip_member_offset(input: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let progress = inflate_gzip_progress(input, Some(limit), HARD_MAX_DECOMPRESSED_BYTES);
    if let Some(message) = progress.error {
        return Err(FactoryError::Value(message));
    }
    if !progress.eof {
        let message = if progress.paused {
            "decompressed output limit reached"
        } else {
            "incomplete or damaged gzip file"
        };
        return Err(FactoryError::Value(message.to_owned()));
    }
    let consumed = progress
        .unused_start
        .map_or(input.len(), |start| start.min(input.len()));
    Ok((progress.output, consumed))
}

#[derive(Clone, Debug, Default)]
struct InflateProgress {
    output: Vec<u8>,
    eof: bool,
    paused: bool,
    unused_start: Option<usize>,
    unconsumed_start: Option<usize>,
    error: Option<String>,
}

fn inflate_gzip_with_hard_limit(
    payload: &[u8],
    max_length: Option<usize>,
    hard_limit: usize,
) -> InflateOutcome {
    let progress = inflate_gzip_progress(payload, max_length, hard_limit);
    let mut outcome = InflateOutcome {
        output: progress.output,
        eof: progress.eof,
        unconsumed_tail: Vec::new(),
        unused_data: Vec::new(),
        error: progress.error,
    };
    if let Some(start) = progress.unconsumed_start {
        outcome.unconsumed_tail = payload[start.min(payload.len())..].to_vec();
    }
    if let Some(start) = progress.unused_start {
        outcome.unused_data = payload[start.min(payload.len())..].to_vec();
    }
    outcome
}

fn inflate_gzip_progress(
    payload: &[u8],
    max_length: Option<usize>,
    hard_limit: usize,
) -> InflateProgress {
    let mut progress = InflateProgress::default();
    let pause_at = max_length.filter(|cap| *cap > 0 && *cap < hard_limit);
    let bounds = InflateBounds {
        pause_at,
        hard_limit,
    };
    if payload.len() < 2 {
        return progress;
    }
    if payload[0] != 0x1f || payload[1] != 0x8b {
        progress.error = Some("incorrect header check".to_owned());
        progress.unconsumed_start = Some(2);
        return progress;
    }
    if payload.len() < 4 {
        return progress;
    }
    if payload[2] != 8 {
        progress.error = Some("unknown compression method".to_owned());
        progress.unconsumed_start = Some(4);
        return progress;
    }
    if payload[3] & 0xe0 != 0 {
        progress.error = Some("unknown header flags set".to_owned());
        progress.unconsumed_start = Some(4);
        return progress;
    }
    if payload.len() < 10 {
        return progress;
    }
    let flags = payload[3];
    let mut position = 10_usize;
    if flags & 0x04 != 0 {
        if position + 2 > payload.len() {
            return progress;
        }
        let extra_len = usize::from(u16::from_le_bytes([
            payload[position],
            payload[position + 1],
        ]));
        position += 2;
        let Some(end) = position.checked_add(extra_len) else {
            return progress;
        };
        if end > payload.len() {
            return progress;
        }
        position = end;
    }
    if flags & 0x08 != 0 {
        let Some(offset) = payload[position..].iter().position(|byte| *byte == 0) else {
            return progress;
        };
        position += offset + 1;
    }
    if flags & 0x10 != 0 {
        let Some(offset) = payload[position..].iter().position(|byte| *byte == 0) else {
            return progress;
        };
        position += offset + 1;
    }
    if flags & 0x02 != 0 {
        if position + 2 > payload.len() {
            return progress;
        }
        let expected = u16::from_le_bytes([payload[position], payload[position + 1]]);
        let actual = (crc32(&payload[..position]) & 0xffff) as u16;
        if expected != actual {
            progress.error = Some("header crc mismatch".to_owned());
            progress.unconsumed_start = Some(position + 2);
            return progress;
        }
        position += 2;
    }

    let mut reader = BitReader::new(payload, position);
    let mut output = Vec::new();
    match inflate_member(payload, &mut reader, &mut output, &bounds) {
        MemberOutcome::Complete { unused_start } => {
            progress.output = output;
            progress.eof = true;
            progress.unused_start = Some(unused_start);
        }
        MemberOutcome::Paused { tail_start } => {
            progress.output = output;
            progress.paused = true;
            progress.unconsumed_start = Some(tail_start);
        }
        MemberOutcome::Truncated { tail_start } => {
            progress.output = output;
            progress.unconsumed_start = Some(tail_start);
        }
        MemberOutcome::Corrupt {
            message,
            tail_start,
        } => {
            progress.output = output;
            progress.error = Some(message.to_owned());
            progress.unconsumed_start = Some(tail_start);
        }
    }
    progress
}

#[derive(Clone, Copy, Debug)]
enum InflateFailure {
    Truncated,
    Corrupt(&'static str),
}

enum MemberOutcome {
    Complete {
        unused_start: usize,
    },
    Paused {
        tail_start: usize,
    },
    Truncated {
        tail_start: usize,
    },
    Corrupt {
        message: &'static str,
        tail_start: usize,
    },
}

#[derive(Clone, Copy)]
struct InflateBounds {
    pause_at: Option<usize>,
    hard_limit: usize,
}

impl InflateBounds {
    fn check(&self, output_len: usize, tail_start: usize) -> Option<MemberOutcome> {
        if output_len >= self.hard_limit {
            return Some(MemberOutcome::Corrupt {
                message: "decompressed size exceeds hard limit",
                tail_start,
            });
        }
        if self.pause_at.is_some_and(|cap| output_len >= cap) {
            return Some(MemberOutcome::Paused { tail_start });
        }
        None
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn read_bits(&mut self, count: u32) -> std::result::Result<u32, InflateFailure> {
        if count == 0 {
            return Ok(0);
        }
        while self.bit_count < count {
            if self.pos >= self.data.len() {
                return Err(InflateFailure::Truncated);
            }
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
        let mask = (1_u64 << count) - 1;
        let value = (self.bit_buf & mask) as u32;
        self.bit_buf >>= count;
        self.bit_count -= count;
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        let remainder = self.bit_count % 8;
        if remainder > 0 {
            self.bit_buf >>= remainder;
            self.bit_count -= remainder;
        }
    }

    fn finish_huffman_block(&mut self) {
        self.bit_buf = 0;
        self.bit_count = 0;
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl Huffman {
    fn build(lengths: &[u8]) -> std::result::Result<Self, &'static str> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            if length > 15 {
                return Err("invalid code length");
            }
            if length > 0 {
                counts[usize::from(length)] += 1;
            }
        }
        let mut left = 1_i32;
        for &count in &counts[1..] {
            left <<= 1;
            left -= i32::from(count);
            if left < 0 {
                return Err("invalid Huffman tree");
            }
        }
        let mut offsets = [0_usize; 16];
        let mut total = 0_usize;
        for length in 1..=15 {
            offsets[length] = total;
            total += usize::from(counts[length]);
        }
        let mut symbols = vec![0_u16; total];
        let mut next = offsets;
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                let index = next[usize::from(length)];
                symbols[index] = u16::try_from(symbol).unwrap_or(u16::MAX);
                next[usize::from(length)] += 1;
            }
        }
        let max_bits = (1..=15)
            .rev()
            .find(|length| counts[*length] > 0)
            .unwrap_or(0);
        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> std::result::Result<u16, InflateFailure> {
        let mut code = 0_u32;
        let mut first = 0_u32;
        let mut index = 0_usize;
        for length in 1..=self.max_bits {
            let bit = reader.read_bits(1)?;
            code = (code << 1) | bit;
            let count = u32::from(self.counts[length]);
            if code >= first && code - first < count {
                let offset = usize::try_from(code - first).unwrap_or(0);
                return Ok(self.symbols[index + offset]);
            }
            index += usize::try_from(count).unwrap_or(0);
            first = (first + count) << 1;
        }
        Err(InflateFailure::Corrupt("invalid Huffman code"))
    }
}

fn read_bits_or_stop(
    reader: &mut BitReader<'_>,
    count: u32,
) -> std::result::Result<u32, MemberOutcome> {
    match reader.read_bits(count) {
        Ok(value) => Ok(value),
        Err(InflateFailure::Truncated) => Err(MemberOutcome::Truncated {
            tail_start: reader.pos,
        }),
        Err(InflateFailure::Corrupt(message)) => Err(MemberOutcome::Corrupt {
            message,
            tail_start: reader.pos,
        }),
    }
}

fn decode_or_stop(
    tree: &Huffman,
    reader: &mut BitReader<'_>,
) -> std::result::Result<u16, MemberOutcome> {
    match tree.decode(reader) {
        Ok(value) => Ok(value),
        Err(InflateFailure::Truncated) => Err(MemberOutcome::Truncated {
            tail_start: reader.pos,
        }),
        Err(InflateFailure::Corrupt(message)) => Err(MemberOutcome::Corrupt {
            message,
            tail_start: reader.pos,
        }),
    }
}

fn build_or_stop(
    tree: std::result::Result<Huffman, &'static str>,
    position: usize,
) -> std::result::Result<Huffman, MemberOutcome> {
    tree.map_err(|message| MemberOutcome::Corrupt {
        message,
        tail_start: position,
    })
}

fn fixed_litlen_tree() -> std::result::Result<Huffman, &'static str> {
    let mut lengths = vec![0_u8; 288];
    for length in &mut lengths[0..=143] {
        *length = 8;
    }
    for length in &mut lengths[144..=255] {
        *length = 9;
    }
    for length in &mut lengths[256..=279] {
        *length = 7;
    }
    for length in &mut lengths[280..=287] {
        *length = 8;
    }
    Huffman::build(&lengths)
}

fn fixed_distance_tree() -> std::result::Result<Huffman, &'static str> {
    Huffman::build(&[5_u8; 32])
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn inflate_member(
    payload: &[u8],
    reader: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    bounds: &InflateBounds,
) -> MemberOutcome {
    let mut final_block = false;
    while !final_block {
        let header = read_bits_or_stop(reader, 3);
        let header = match header {
            Ok(value) => value,
            Err(outcome) => return outcome,
        };
        final_block = header & 1 != 0;
        let block_type = (header >> 1) & 3;
        let result = match block_type {
            0 => inflate_stored(reader, output, bounds),
            1 => {
                let litlen = match build_or_stop(fixed_litlen_tree(), reader.pos) {
                    Ok(tree) => tree,
                    Err(outcome) => return outcome,
                };
                let distance = match build_or_stop(fixed_distance_tree(), reader.pos) {
                    Ok(tree) => tree,
                    Err(outcome) => return outcome,
                };
                inflate_huffman_block(reader, output, bounds, &litlen, &distance)
            }
            2 => inflate_dynamic_block(reader, output, bounds),
            _ => Err(MemberOutcome::Corrupt {
                message: "invalid block type",
                tail_start: reader.pos,
            }),
        };
        match result {
            Ok(Some(tail_start)) => return MemberOutcome::Paused { tail_start },
            Ok(None) => {}
            Err(outcome) => return outcome,
        }
    }
    reader.finish_huffman_block();
    let trailer_start = reader.pos;
    if payload.len().saturating_sub(trailer_start) < 8 {
        return MemberOutcome::Truncated {
            tail_start: payload.len(),
        };
    }
    let expected_crc = u32::from_le_bytes([
        payload[trailer_start],
        payload[trailer_start + 1],
        payload[trailer_start + 2],
        payload[trailer_start + 3],
    ]);
    let expected_size = u32::from_le_bytes([
        payload[trailer_start + 4],
        payload[trailer_start + 5],
        payload[trailer_start + 6],
        payload[trailer_start + 7],
    ]);
    if crc32(output.as_slice()) != expected_crc {
        return MemberOutcome::Corrupt {
            message: "incorrect data check",
            tail_start: trailer_start + 4,
        };
    }
    let actual_size = u32::try_from(output.len())
        .unwrap_or_else(|_| u32::try_from(output.len() & 0xffff_ffff).unwrap_or(0));
    if actual_size != expected_size {
        return MemberOutcome::Corrupt {
            message: "incorrect length check",
            tail_start: trailer_start + 8,
        };
    }
    MemberOutcome::Complete {
        unused_start: trailer_start + 8,
    }
}

fn inflate_stored(
    reader: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    bounds: &InflateBounds,
) -> std::result::Result<Option<usize>, MemberOutcome> {
    reader.align_to_byte();
    let length = read_bits_or_stop(reader, 16)?;
    let inverse = read_bits_or_stop(reader, 16)?;
    if inverse != ((!length) & 0xffff) {
        return Err(MemberOutcome::Corrupt {
            message: "invalid stored block lengths",
            tail_start: reader.pos,
        });
    }
    let count = length as usize;
    if count > 0
        && let Some(outcome) = bounds.check(output.len(), reader.pos)
    {
        return Err(outcome);
    }
    for _ in 0..count {
        if let Some(outcome) = bounds.check(output.len(), reader.pos) {
            return Err(outcome);
        }
        let byte = read_bits_or_stop(reader, 8)?;
        output.push(byte as u8);
    }
    Ok(None)
}

fn inflate_huffman_block(
    reader: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    bounds: &InflateBounds,
    litlen: &Huffman,
    distance: &Huffman,
) -> std::result::Result<Option<usize>, MemberOutcome> {
    loop {
        let symbol = decode_or_stop(litlen, reader)?;
        if symbol < 256 {
            if let Some(outcome) = bounds.check(output.len(), reader.pos) {
                return Err(outcome);
            }
            output.push(symbol as u8);
        } else if symbol == 256 {
            return Ok(None);
        } else if symbol <= 285 {
            let index = usize::from(symbol - 257);
            let extra = read_bits_or_stop(reader, u32::from(LENGTH_EXTRA[index]))?;
            let length = u32::from(LENGTH_BASE[index]) + extra;
            let distance_symbol = decode_or_stop(distance, reader)?;
            if distance_symbol > 29 {
                return Err(MemberOutcome::Corrupt {
                    message: "invalid distance code",
                    tail_start: reader.pos,
                });
            }
            let distance_index = usize::from(distance_symbol);
            let distance_extra = read_bits_or_stop(reader, u32::from(DIST_EXTRA[distance_index]))?;
            let distance_value = u32::from(DIST_BASE[distance_index]) + distance_extra;
            let distance_usize = distance_value as usize;
            if distance_usize == 0 || distance_usize > output.len() {
                return Err(MemberOutcome::Corrupt {
                    message: "invalid distance too far back",
                    tail_start: reader.pos,
                });
            }
            let mut remaining = length as usize;
            while remaining > 0 {
                if let Some(outcome) = bounds.check(output.len(), reader.pos) {
                    return Err(outcome);
                }
                let source = output.len() - distance_usize;
                let byte = output[source];
                output.push(byte);
                remaining -= 1;
            }
        } else {
            return Err(MemberOutcome::Corrupt {
                message: "invalid literal/length code",
                tail_start: reader.pos,
            });
        }
    }
}

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn inflate_dynamic_block(
    reader: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    bounds: &InflateBounds,
) -> std::result::Result<Option<usize>, MemberOutcome> {
    let hlit = read_bits_or_stop(reader, 5)? as usize + 257;
    let hdist = read_bits_or_stop(reader, 5)? as usize + 1;
    let hclen = read_bits_or_stop(reader, 4)? as usize + 4;
    let mut code_lengths = [0_u8; 19];
    for index in 0..hclen {
        code_lengths[CODE_LENGTH_ORDER[index]] = read_bits_or_stop(reader, 3)? as u8;
    }
    let code_tree = build_or_stop(Huffman::build(&code_lengths), reader.pos)?;
    let total = hlit + hdist;
    let mut lengths: Vec<u8> = Vec::with_capacity(total);
    while lengths.len() < total {
        let symbol = decode_or_stop(&code_tree, reader)?;
        match symbol {
            0..=15 => lengths.push(symbol as u8),
            16 => {
                let Some(last) = lengths.last().copied() else {
                    return Err(MemberOutcome::Corrupt {
                        message: "invalid bit length repeat",
                        tail_start: reader.pos,
                    });
                };
                let repeat = read_bits_or_stop(reader, 2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(MemberOutcome::Corrupt {
                        message: "invalid bit length repeat",
                        tail_start: reader.pos,
                    });
                }
                for _ in 0..repeat {
                    lengths.push(last);
                }
            }
            17 => {
                let repeat = read_bits_or_stop(reader, 3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(MemberOutcome::Corrupt {
                        message: "invalid bit length repeat",
                        tail_start: reader.pos,
                    });
                }
                lengths.extend(std::iter::repeat_n(0_u8, repeat));
            }
            18 => {
                let repeat = read_bits_or_stop(reader, 7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err(MemberOutcome::Corrupt {
                        message: "invalid bit length repeat",
                        tail_start: reader.pos,
                    });
                }
                lengths.extend(std::iter::repeat_n(0_u8, repeat));
            }
            _ => {
                return Err(MemberOutcome::Corrupt {
                    message: "invalid code length symbol",
                    tail_start: reader.pos,
                });
            }
        }
    }
    if lengths.get(256).copied().unwrap_or(0) == 0 {
        return Err(MemberOutcome::Corrupt {
            message: "missing end-of-block code",
            tail_start: reader.pos,
        });
    }
    let litlen = build_or_stop(Huffman::build(&lengths[..hlit]), reader.pos)?;
    let distance = build_or_stop(Huffman::build(&lengths[hlit..]), reader.pos)?;
    inflate_huffman_block(reader, output, bounds, &litlen, &distance)
}

/// Compress bytes into a single deterministic gzip member.
///
/// `level` mirrors `gzip.compress(compresslevel=...)`: `-1` selects the
/// default level, `0` emits stored blocks, and `1..=9` emit a fixed-Huffman
/// literal block. Header `mtime` is zero and the OS byte is `0xff`.
pub fn gzip_compress(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    let effective = match level {
        -1 => 6,
        0..=9 => level,
        _ => {
            return Err(FactoryError::Value("Bad compression level".to_owned()));
        }
    };
    let xfl: u8 = if level == -1 {
        0
    } else if level < 2 {
        4
    } else if level > 8 {
        2
    } else {
        0
    };
    let mut output = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, xfl, 0xff];
    let mut writer = BitWriter::default();
    if effective == 0 {
        write_stored_blocks(&mut writer, raw);
    } else {
        write_fixed_literals(&mut writer, raw);
    }
    output.extend_from_slice(&writer.finish());
    output.extend_from_slice(&crc32(raw).to_le_bytes());
    let size = u32::try_from(raw.len())
        .unwrap_or_else(|_| u32::try_from(raw.len() & 0xffff_ffff).unwrap_or(0));
    output.extend_from_slice(&size.to_le_bytes());
    Ok(output)
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    bits: u32,
}

impl BitWriter {
    fn write_bit(&mut self, bit: bool) {
        if bit {
            self.current |= 1 << self.bits;
        }
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.bits = 0;
        }
    }

    fn write_bits_lsb(&mut self, value: u32, count: u32) {
        for index in 0..count {
            self.write_bit((value >> index) & 1 != 0);
        }
    }

    fn write_code(&mut self, code: u32, length: u32) {
        for index in (0..length).rev() {
            self.write_bit((code >> index) & 1 != 0);
        }
    }

    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.bytes.push(self.current);
            self.current = 0;
            self.bits = 0;
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.bytes
    }
}

fn write_stored_blocks(writer: &mut BitWriter, raw: &[u8]) {
    if raw.is_empty() {
        writer.write_bit(true);
        writer.write_bits_lsb(0, 2);
        writer.align_byte();
        writer.write_bytes(&[0, 0, 0xff, 0xff]);
        return;
    }
    let chunks: Vec<&[u8]> = raw.chunks(65_535).collect();
    let last_index = chunks.len().saturating_sub(1);
    for (index, chunk) in chunks.into_iter().enumerate() {
        writer.write_bit(index == last_index);
        writer.write_bits_lsb(0, 2);
        writer.align_byte();
        let length = u16::try_from(chunk.len()).unwrap_or(u16::MAX);
        let inverse = !length;
        writer.write_bytes(&length.to_le_bytes());
        writer.write_bytes(&inverse.to_le_bytes());
        writer.write_bytes(chunk);
    }
}

fn write_fixed_literals(writer: &mut BitWriter, raw: &[u8]) {
    writer.write_bit(true);
    writer.write_bits_lsb(1, 2);
    for &byte in raw {
        if byte <= 143 {
            writer.write_code(0x30 + u32::from(byte), 8);
        } else {
            writer.write_code(0x190 + u32::from(byte - 144), 9);
        }
    }
    writer.write_code(0, 7);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn hard_ceiling_applies_to_none_and_zero_caps() {
        assert_eq!(HARD_MAX_DECOMPRESSED_BYTES, 64 * 1024 * 1024);

        let raw = vec![b'a'; 128];
        let compressed = gzip_compress(&raw, 6).unwrap();
        for cap in [None, Some(0), Some(usize::MAX)] {
            let outcome = inflate_gzip_with_hard_limit(&compressed, cap, 32);
            assert!(!outcome.eof);
            assert!(outcome.error.is_some());
            assert_eq!(outcome.output.len(), 32);
        }

        let limited = inflate_gzip_with_hard_limit(&compressed, Some(16), 32);
        assert!(!limited.eof);
        assert_eq!(limited.error, None);
        assert_eq!(limited.output.len(), 16);

        let exact = inflate_gzip_with_hard_limit(&compressed, None, raw.len());
        assert!(exact.eof);
        assert_eq!(exact.error, None);
        assert_eq!(exact.output, raw);
    }
}
