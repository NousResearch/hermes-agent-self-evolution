//! Compact ordered bitsets for coverage and fault-selection instruments.

/// Fixed-width bit vector backed by little-endian 64-bit words.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BitSet {
    /// Packed words; bit `i` lives in word `i / 64` at offset `i % 64`.
    words: Vec<u64>,
    /// Number of bit positions within the configured width.
    width: usize,
}

impl BitSet {
    /// Create an empty bitset with room for `bits` positions.
    pub(crate) fn new(bits: usize) -> Self {
        Self {
            words: vec![0; bits.div_ceil(64)],
            width: bits,
        }
    }

    /// Create a bitset with the lowest `bits` positions set.
    pub(crate) fn full(bits: usize) -> Self {
        let mut set = Self::new(bits);
        for index in 0..bits {
            set.set(index);
        }
        set
    }

    /// Set one bit position, ignoring positions beyond the configured width.
    pub(crate) fn set(&mut self, index: usize) {
        if index >= self.width {
            return;
        }
        if let Some(word) = self.words.get_mut(index / 64) {
            *word |= 1_u64 << (index % 64);
        }
    }

    /// Return true when no bit is set.
    pub(crate) fn is_empty(&self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    /// Count the set bits.
    pub(crate) fn count_ones(&self) -> usize {
        self.words
            .iter()
            .map(|word| usize::try_from(word.count_ones()).unwrap_or(usize::MAX))
            .sum()
    }

    /// Union another bitset into this one.
    pub(crate) fn union_assign(&mut self, other: &Self) {
        self.width = self.width.max(other.width);
        if other.words.len() > self.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for (target, source) in self.words.iter_mut().zip(&other.words) {
            *target |= *source;
        }
    }

    /// Intersection of two bitsets.
    pub(crate) fn intersection(&self, other: &Self) -> Self {
        let words = self
            .words
            .iter()
            .zip(&other.words)
            .map(|(left, right)| left & right)
            .collect();
        Self {
            words,
            width: self.width.min(other.width),
        }
    }

    /// Bits present in this set but absent from `other`.
    pub(crate) fn and_not(&self, other: &Self) -> Self {
        let words = self
            .words
            .iter()
            .enumerate()
            .map(|(index, word)| word & !other.words.get(index).copied().unwrap_or(0))
            .collect();
        Self {
            words,
            width: self.width,
        }
    }
}
