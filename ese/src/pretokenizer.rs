//! `BertNormalizer` and `BertPreTokenizer`, as implemented by the
//! `tokenizers` crate, fused into one streaming pass that never allocates.
//!
//! Special added tokens are handled the way `tokenizers` does: matched
//! literally on the raw input before any normalization (so `[SEP]` matches
//! and `[sep]` does not), each becoming one token regardless of
//! `add_special_tokens`. Added tokens that are not special but are also
//! matched on the raw input (`normalized: false`; a multilingual model may
//! carry tens of thousands of CJK words this way) are found the same way,
//! leftmost-longest, through the model's lookup table (see [`AddedTokens`]).
//!
//! A `FixedLength` pre-tokenizer after `BertPreTokenizer` cuts every word
//! into pieces of a fixed number of characters; with it no word is ever
//! overlong (see `TokenizerConfig::chunk_len`).
//!
//! ASCII is classified and lowercased 64 bytes at a time with comparisons
//! that LLVM vectorizes, and its words are found from bitmasks and handed
//! to the callback straight from the block, without per-byte branches.
//! Everything else (non-ASCII, dropped control bytes, a possible special
//! token) goes through a per-character path: character classes and
//! normalized forms come from `ese-unicode`'s precomputed table, one lookup
//! per character, and characters collect in a fixed stack buffer until
//! whitespace, punctuation or a CJK character ends the word. `WordPiece` turns
//! any word longer than `max_word_len` characters into a single unknown
//! token, so a word that overflows the limit is reported as `overlong` and
//! its remaining characters are not stored.

use ese_unicode::{class, class_of, normalize};

use crate::{TokenizerConfig, phf};

/// How a word handed to the callback should be looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordKind {
    /// Normalized text: `WordPiece` applies.
    Normal,
    /// Longer than `max_word_len` characters: a single unknown token.
    Overlong,
    /// A special token matched literally on the raw input: one exact lookup.
    Literal,
    /// A non-special added token matched literally on the raw input. `hash`
    /// is its key hash in the added-token namespace
    /// ([`phf::hash_added`]), which [`WordSink::has_added`] has confirmed.
    Added,
}

/// Non-special added tokens matched literally on the raw input, before
/// normalization, like special tokens. There can be tens of thousands, so
/// they are not listed: each is a key of the model's lookup table, in a
/// namespace no normalized word can collide with ([`phf::hash_added`]), and
/// a candidate is confirmed by probing the table ([`WordSink::has_added`]).
/// This struct only bounds the candidates worth probing.
#[derive(Clone, Copy, Debug)]
pub struct AddedTokens {
    /// Bytes in the longest token; 0 when the model has none. At most
    /// [`AddedTokens::MAX_BYTES`].
    pub max_bytes: usize,
    /// Bit `n` is set when some token is `n` bytes long.
    pub len_mask: u64,
    /// Bit `c - first_lo` of `first_bits` is set when some token starts
    /// with the character `c`.
    pub first_lo: u32,
    pub first_bits: &'static [u64],
}

impl AddedTokens {
    /// Longest added token the runtime can match, in bytes (one bit of
    /// [`AddedTokens::len_mask`] per length).
    pub const MAX_BYTES: usize = 63;

    /// A model without such tokens.
    pub const NONE: Self = Self {
        max_bytes: 0,
        len_mask: 0,
        first_lo: 0,
        first_bits: &[],
    };

    /// Whether some token starts with `ch`.
    #[inline(always)]
    fn starts_with(&self, ch: char) -> bool {
        let d = (ch as u32).wrapping_sub(self.first_lo) as usize;
        match self.first_bits.get(d / 64) {
            Some(w) => (w >> (d % 64)) & 1 != 0,
            None => false,
        }
    }
}

/// Pop the first token from block bitmasks: `starts` has a bit at every
/// token's first byte, `ends` at every token's last byte. Returns the
/// token's first and last byte offsets.
#[inline(always)]
pub fn next_token(starts: &mut u64, ends: u64) -> (usize, usize) {
    let s = starts.trailing_zeros() as usize;
    *starts &= *starts - 1;
    let e = s + (ends >> s).trailing_zeros() as usize;
    (s, e)
}

/// Receives pre-tokens, in input order.
pub trait WordSink {
    /// One pre-token; `hash` is its key hash (`phf::hash_key`; 0 for a
    /// literal special token or an overlong word).
    fn word(&mut self, word: &str, kind: WordKind, hash: u64);

    /// Whether `hash` ([`phf::hash_added`]) is the key of an added token.
    /// Only called for a model with [`AddedTokens`]; the default knows none.
    #[inline(always)]
    fn has_added(&mut self, _hash: u64) -> bool {
        false
    }

    /// Consecutive pre-tokens from one block, given as bitmasks over `text`
    /// (see [`next_token`]); all ASCII, each at most `BLOCK` bytes. A token
    /// longer than `max_chars` is overlong. The default hashes them and hands
    /// them to [`WordSink::word`] one at a time; a sink can override it to
    /// look all of them up before using any, so the lookups' memory loads
    /// overlap.
    #[inline(always)]
    fn block_words(&mut self, text: &[u8; BLOCK + 8], starts: u64, ends: u64, max_chars: usize) {
        let mut starts = starts;
        while starts != 0 {
            let (s, e) = next_token(&mut starts, ends);
            let (word, kind, hash) = block_token(text, s, e, max_chars);
            self.word(word, kind, hash);
        }
    }
}

/// The token `text[s..=e]` of a block: its text, kind and key hash.
#[inline(always)]
pub fn block_token(
    text: &[u8; BLOCK + 8],
    s: usize,
    e: usize,
    max_chars: usize,
) -> (&str, WordKind, u64) {
    let len = e - s + 1;
    // SAFETY: block tokens are ASCII.
    let word = unsafe { core::str::from_utf8_unchecked(&text[s..=e]) };
    if len > max_chars {
        (word, WordKind::Overlong, 0)
    } else {
        (word, WordKind::Normal, phf::hash_padded(&text[s..], len))
    }
}

impl<F: FnMut(&str, WordKind, u64)> WordSink for F {
    #[inline(always)]
    fn word(&mut self, word: &str, kind: WordKind, hash: u64) {
        self(word, kind, hash);
    }
}

/// Bytes of stack reserved for one normalized word. Must hold
/// `max_word_len` characters of up to four bytes each; the `include_model!`
/// macro asserts this at compile time.
pub const WORD_BUF: usize = 512;

struct WordBuf {
    /// The word, plus eight bytes of slack so [`phf::hash_padded`] can read
    /// whole chunks past its end.
    buf: [u8; WORD_BUF + 8],
    len: usize,
    chars: usize,
    /// Most characters one word may hold: `chunk_len` when `split`,
    /// `max_word_len` otherwise.
    max_chars: usize,
    /// `FixedLength`: a word that reaches `max_chars` is handed on and a new
    /// one begins, instead of the whole word becoming overlong.
    split: bool,
    overlong: bool,
}

impl WordBuf {
    #[inline(always)]
    fn new(cfg: &TokenizerConfig) -> Self {
        let split = cfg.chunk_len != 0;
        WordBuf {
            buf: [0; WORD_BUF + 8],
            len: 0,
            chars: 0,
            max_chars: if split {
                cfg.chunk_len
            } else {
                cfg.max_word_len
            },
            split,
            overlong: false,
        }
    }

    /// The word cannot take another `n` bytes. When splitting, a full word
    /// is handed to `f` and the caller goes on with an empty one (`true`);
    /// otherwise the word is overlong (`false`).
    #[cold]
    #[inline(never)]
    fn overflow<F: WordSink>(&mut self, n: usize, f: &mut F) -> bool {
        if self.split && self.chars == self.max_chars && n <= WORD_BUF {
            self.flush(f);
            true
        } else {
            self.overlong = true;
            false
        }
    }

    #[inline(always)]
    fn push<F: WordSink>(&mut self, ch: char, f: &mut F) {
        if self.overlong {
            return;
        }
        let n = ch.len_utf8();
        if (self.chars >= self.max_chars || self.len + n > WORD_BUF) && !self.overflow(n, f) {
            return;
        }
        self.chars += 1;
        ch.encode_utf8(&mut self.buf[self.len..]);
        self.len += n;
    }

    /// Push one ASCII byte that is already normalized.
    #[inline(always)]
    fn push_ascii<F: WordSink>(&mut self, b: u8, f: &mut F) {
        if self.overlong {
            return;
        }
        if (self.chars >= self.max_chars || self.len >= WORD_BUF) && !self.overflow(1, f) {
            return;
        }
        self.chars += 1;
        self.buf[self.len] = b;
        self.len += 1;
    }

    /// Push the first `n` bytes of `src`, ASCII and already normalized. Same
    /// result as `push_ascii` on each byte: once the word passes `max_chars`
    /// (or the buffer) it is overlong and nothing more is stored. Copies
    /// whole eight-byte chunks (a variable-length copy becomes a `memcpy`
    /// call), so `src` must extend to the next multiple of eight past `n`.
    #[inline(always)]
    fn push_run<F: WordSink>(&mut self, src: &[u8], n: usize, f: &mut F) {
        if self.overlong {
            return;
        }
        if self.chars + n > self.max_chars || self.len + n > WORD_BUF {
            if self.split {
                // The run crosses a piece boundary: byte by byte.
                self.push_run_split(src, n, f);
            } else {
                self.overlong = true;
            }
            return;
        }
        self.chars += n;
        // `len + n <= WORD_BUF`, so the rounded-up copy stays inside the
        // eight bytes of slack.
        for k in (0..n).step_by(8) {
            let chunk: [u8; 8] = src[k..k + 8].try_into().unwrap();
            self.buf[self.len + k..self.len + k + 8].copy_from_slice(&chunk);
        }
        self.len += n;
    }

    #[cold]
    #[inline(never)]
    fn push_run_split<F: WordSink>(&mut self, src: &[u8], n: usize, f: &mut F) {
        for &b in &src[..n] {
            self.push_ascii(b, f);
        }
    }

    #[inline(always)]
    fn pending(&self) -> bool {
        self.len > 0 || self.overlong
    }

    #[inline(always)]
    fn flush<F: WordSink>(&mut self, f: &mut F) {
        if self.len > 0 || self.overlong {
            // SAFETY: only whole chars are ever encoded into `buf[..len]`.
            let word = unsafe { core::str::from_utf8_unchecked(&self.buf[..self.len]) };
            if self.overlong {
                f.word(word, WordKind::Overlong, 0);
            } else {
                f.word(
                    word,
                    WordKind::Normal,
                    phf::hash_padded(&self.buf, self.len),
                );
            }
        }
        self.len = 0;
        self.chars = 0;
        self.overlong = false;
    }
}

/// What the fast path does with one input byte. Built once per model by
/// [`AsciiTable::new`] from the normalizer flags and the special tokens.
#[derive(Debug)]
pub struct AsciiTable {
    /// Per input byte: one of the `CLASS_*` codes, or'd with
    /// `SPECIAL_START` if a special token begins with that byte and
    /// `ADDED_START` if an [`AddedTokens`] token does.
    class: [u8; 256],
    /// Per ASCII byte: the normalized byte to store for a word character.
    lower: [u8; 128],
    /// The flags the table was built with; the block classifier in
    /// [`for_each_word`] recomputes the classes from them with comparisons
    /// (which vectorize) instead of loading from `class`.
    clean_text: bool,
    lowercase: bool,
    /// Distinct ASCII first bytes of the special and added tokens, padded
    /// with `0xFF` (never a fast-path byte). If there are more than fit,
    /// `special_first_overflow` is set and the classifier consults `class`
    /// instead. Non-ASCII first bytes need no slot: every non-ASCII byte
    /// already takes the per-character path.
    special_first: [u8; SPECIAL_FIRSTS],
    nfirst: usize,
    special_first_overflow: bool,
}

/// Distinct ASCII first bytes of literal tokens the block classifier
/// compares against.
const SPECIAL_FIRSTS: usize = 4;

const CLASS_WORD: u8 = 0;
const CLASS_SPACE: u8 = 1;
const CLASS_PUNCT: u8 = 2;
const CLASS_DROP: u8 = 3;
const CLASS_NON_ASCII: u8 = 4;
const CLASS_MASK: u8 = 0x0F;
const SPECIAL_START: u8 = 0x80;
const ADDED_START: u8 = 0x40;
/// A token matched literally on the raw input may begin with this byte.
const LITERAL_START: u8 = SPECIAL_START | ADDED_START;

impl AsciiTable {
    /// The table for a normalizer with these flags and special tokens. It
    /// reproduces, for ASCII, exactly what the general per-character path
    /// does: `clean_text` drops controls and splits on whitespace,
    /// punctuation is isolated, letters are lowercased if `lowercase`.
    pub const fn new(clean_text: bool, lowercase: bool, special_tokens: &[&str]) -> Self {
        let mut class = [CLASS_NON_ASCII; 256];
        let mut lower = [0u8; 128];
        let mut b = 0usize;
        while b < 128 {
            let c = b as u8;
            let is_punct = matches!(c, 33..=47 | 58..=64 | 91..=96 | 123..=126);
            let cls = if clean_text {
                if c == 0 || (c.is_ascii_control() && !matches!(c, b'\t' | b'\n' | b'\r')) {
                    CLASS_DROP
                } else if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
                    CLASS_SPACE
                } else if is_punct {
                    CLASS_PUNCT
                } else {
                    CLASS_WORD
                }
            } else if matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
                // `char::is_whitespace` for ASCII.
                CLASS_SPACE
            } else if is_punct {
                CLASS_PUNCT
            } else {
                CLASS_WORD
            };
            class[b] = cls;
            lower[b] = if lowercase { c.to_ascii_lowercase() } else { c };
            b += 1;
        }
        let mut tab = Self {
            class,
            lower,
            clean_text,
            lowercase,
            special_first: [0xFF; SPECIAL_FIRSTS],
            nfirst: 0,
            special_first_overflow: false,
        };
        let mut t = 0;
        while t < special_tokens.len() {
            let bytes = special_tokens[t].as_bytes();
            if !bytes.is_empty() {
                tab = tab.literal_start(bytes[0], SPECIAL_START);
            }
            t += 1;
        }
        tab
    }

    /// Also send the bytes that begin an [`AddedTokens`] token (their
    /// distinct first bytes) to the per-character path.
    pub const fn with_added_first_bytes(mut self, first_bytes: &[u8]) -> Self {
        let mut t = 0;
        while t < first_bytes.len() {
            self = self.literal_start(first_bytes[t], ADDED_START);
            t += 1;
        }
        self
    }

    /// Mark `b0` as the first byte of a literal token of kind `flag`.
    const fn literal_start(mut self, b0: u8, flag: u8) -> Self {
        self.class[b0 as usize] |= flag;
        if b0 >= 0x80 {
            return self;
        }
        let mut seen = false;
        let mut k = 0;
        while k < self.nfirst {
            seen |= self.special_first[k] == b0;
            k += 1;
        }
        if !seen {
            if self.nfirst < SPECIAL_FIRSTS {
                self.special_first[self.nfirst] = b0;
                self.nfirst += 1;
            } else {
                self.special_first_overflow = true;
            }
        }
        self
    }
}

/// Bytes classified at a time by [`for_each_word`]'s fast path, and so the
/// most tokens one [`WordSink::block_words`] call can carry.
pub const BLOCK: usize = 64;

/// One block's classification: bit `j` describes byte `j`. `slow` bytes
/// (non-ASCII, dropped controls, possible special-token starts) go through
/// [`scalar_step`]; every other byte is a word byte, punctuation or space.
struct Masks {
    word: u64,
    punct: u64,
    slow: u64,
}

/// Bits `p..cut` set.
#[inline(always)]
fn range_mask(p: usize, cut: usize) -> u64 {
    let below_cut = if cut >= 64 { !0 } else { (1u64 << cut) - 1 };
    below_cut & (!0u64 << p)
}

/// Bit `k` of the result is the top bit of byte `k` of `x`: eight bytes of
/// all-ones or all-zeros flags packed into eight bits with one multiply.
/// Each flag bit lands on a distinct bit of the product, so nothing carries.
#[inline(always)]
fn pack8(x: u64) -> u64 {
    (((x >> 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

/// Pack 64 byte flags (0x00 or 0xFF) into a bitmask.
#[inline(always)]
fn pack64(flags: &[u8; BLOCK]) -> u64 {
    let mut m = 0;
    for (k, chunk) in flags.as_chunks::<8>().0.iter().enumerate() {
        m |= pack8(u64::from_le_bytes(*chunk)) << (8 * k);
    }
    m
}

/// Classify and normalize one block. The per-byte part is a plain map from
/// bytes to flag bytes using comparisons only (no table loads, no branches),
/// which LLVM vectorizes; the flags are then packed to bitmasks eight bytes
/// at a time. Agrees with [`AsciiTable::class`] and [`AsciiTable::lower`]
/// for every byte (tested).
#[inline(always)]
fn classify(tab: &AsciiTable, b: &[u8; BLOCK], low: &mut [u8; BLOCK + 8]) -> Masks {
    let clean = tab.clean_text;
    let lowercase = tab.lowercase;
    let firsts = tab.special_first;
    let mut word = [0u8; BLOCK];
    let mut punct = [0u8; BLOCK];
    let mut slow = [0u8; BLOCK];
    for j in 0..BLOCK {
        let c = b[j];
        let is_punct = (33..=47).contains(&c)
            | (58..=64).contains(&c)
            | (91..=96).contains(&c)
            | (123..=126).contains(&c);
        let tnr = (c == b'\t') | (c == b'\n') | (c == b'\r');
        let space = (c == b' ') | tnr | (!clean & ((c == 0x0B) | (c == 0x0C)));
        let drop = clean & ((c < 32) | (c == 127)) & !tnr;
        let special = (c == firsts[0]) | (c == firsts[1]) | (c == firsts[2]) | (c == firsts[3]);
        let is_slow = (c >= 0x80) | drop | special;
        word[j] = 0u8.wrapping_sub(u8::from(!(is_punct | space | is_slow)));
        punct[j] = 0u8.wrapping_sub(u8::from(is_punct & !special));
        slow[j] = 0u8.wrapping_sub(u8::from(is_slow));
        let upper = lowercase & c.is_ascii_uppercase();
        low[j] = c | (u8::from(upper) << 5);
    }
    let mut m = Masks {
        word: pack64(&word),
        punct: pack64(&punct),
        slow: pack64(&slow),
    };
    if tab.special_first_overflow {
        for (j, &c) in b.iter().enumerate() {
            if tab.class[c as usize] & LITERAL_START != 0 {
                m.slow |= 1 << j;
                m.word &= !(1 << j);
                m.punct &= !(1 << j);
            }
        }
    }
    m
}

/// Emit the tokens of block bytes `p..cut`, all word bytes, punctuation or
/// space. Tokens that start and end inside the range go to `f` as one batch
/// of bitmasks over the block's own buffers. Only a word
/// that continues a pending one (from an earlier block or a slow byte) or
/// may continue past `cut` goes through `w`. `at_end` means the input ends
/// at `cut`, so nothing continues past it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fast_segment<F: WordSink>(
    w: &mut WordBuf,
    f: &mut F,
    low: &[u8; BLOCK + 8],
    m: &Masks,
    p: usize,
    cut: usize,
    at_end: bool,
) {
    let range = range_mask(p, cut);
    let word = m.word & range;
    let punct = m.punct & range;
    // Word bytes whose previous byte is also a word byte in this range.
    let cont = word & (word << 1);
    let mut start = (word | punct) & !cont;
    let end = punct | (word & !(word >> 1));
    // A pending word continues only into a word byte.
    if w.pending() && (word >> p) & 1 == 0 {
        w.flush(f);
    }
    let last = cut - 1;
    // A word byte at `p` continues the pending word: finish it through `w`.
    if w.pending() {
        let (s, e) = next_token(&mut start, end);
        w.push_run(&low[s..], e - s + 1, f);
        if e == last && !at_end {
            return;
        }
        w.flush(f);
    }
    // A word reaching `cut` may continue past it: it goes into `w` after the
    // others. It is the last token, so its start is the highest bit.
    let tail = if start != 0 && !at_end && (word >> last) & 1 != 0 {
        let s = 63 - start.leading_zeros() as usize;
        start &= !(1 << s);
        Some(s)
    } else {
        None
    };
    // Everything else starts and ends inside the range: one batch.
    if start != 0 {
        f.block_words(low, start, end, w.max_chars);
    }
    if let Some(s) = tail {
        w.push_run(&low[s..], last - s + 1, f);
    }
}

/// Normalize `input` and hand every pre-token to `f`, in order: runs of
/// tokens found inside one block through [`WordSink::block_words`], every
/// other token through [`WordSink::word`]. Normalization is
/// `BertNormalizer`'s: `clean_text`, CJK padding, accent stripping (NFD, drop
/// non-spacing marks), lowercasing, each gated by its flag. Splitting is
/// `BertPreTokenizer`'s: whitespace separates, punctuation is isolated.
/// Special tokens are matched literally first.
///
/// Input is classified 64 bytes at a time into bitmasks (see `classify`);
/// runs of plain ASCII are tokenized from the masks without per-byte
/// branches, and each remaining byte (non-ASCII, dropped controls, a possible
/// special token) takes the per-character `scalar_step`, after which the
/// block's masks are reused from the next position.
#[inline]
#[expect(
    clippy::missing_panics_doc,
    reason = "the only `unwrap` converts a slice of exactly BLOCK bytes"
)]
pub fn for_each_word<F: WordSink>(cfg: &TokenizerConfig, input: &str, mut f: F) {
    let mut word_buf = WordBuf::new(cfg);
    let w = &mut word_buf;
    let tab = cfg.ascii;
    let bytes = input.as_bytes();
    let len = bytes.len();
    // Eight bytes of slack for `phf::hash_padded`.
    let mut low = [0u8; BLOCK + 8];
    let mut i = 0;
    while i < len {
        let n = (len - i).min(BLOCK);
        let block: [u8; BLOCK] = if n == BLOCK {
            bytes[i..i + BLOCK].try_into().unwrap()
        } else {
            // Padding is outside every range used below.
            let mut b = [b' '; BLOCK];
            b[..n].copy_from_slice(&bytes[i..]);
            b
        };
        let m = classify(tab, &block, &mut low);
        let mut p = 0;
        loop {
            let slow = m.slow & range_mask(p, n);
            let cut = if slow == 0 {
                n
            } else {
                slow.trailing_zeros() as usize
            };
            if cut > p {
                let at_end = cut == n && i + n == len;
                fast_segment(w, &mut f, &low, &m, p, cut, at_end);
            }
            if cut == n {
                i += n;
                break;
            }
            let next = scalar_step(cfg, input, i + cut, w, &mut f);
            if next >= i + n {
                i = next;
                break;
            }
            p = next - i;
        }
    }
    w.flush(&mut f);
}

/// The per-character pre-tokenizer: handle the character (or special token)
/// at byte `i` and return the index after it. Used for the bytes
/// [`classify`] marks slow; on its own, in a loop, it is the whole
/// pre-tokenizer (the reference the block path is tested against).
#[inline(never)]
fn scalar_step<F: WordSink>(
    cfg: &TokenizerConfig,
    input: &str,
    i: usize,
    w: &mut WordBuf,
    f: &mut F,
) -> usize {
    let tab = cfg.ascii;
    let bytes = input.as_bytes();
    let b = bytes[i];
    let class = tab.class[b as usize];
    if class & LITERAL_START != 0 {
        // Leftmost-longest over both kinds of literal token, as `tokenizers`
        // matches them with one automaton.
        let special = if class & SPECIAL_START != 0 {
            cfg.special_tokens
                .iter()
                .filter(|t| bytes[i..].starts_with(t.as_bytes()))
                .max_by_key(|t| t.len())
        } else {
            None
        };
        if class & ADDED_START != 0
            && let Some((len, hash)) =
                match_added(&cfg.added, input, i, special.map_or(0, |t| t.len()), f)
        {
            w.flush(f);
            f.word(&input[i..i + len], WordKind::Added, hash);
            return i + len;
        }
        if let Some(t) = special {
            w.flush(f);
            f.word(t, WordKind::Literal, 0);
            return i + t.len();
        }
    }
    match class & CLASS_MASK {
        CLASS_WORD => {
            w.push_ascii(tab.lower[b as usize], f);
            i + 1
        }
        CLASS_SPACE => {
            w.flush(f);
            i + 1
        }
        CLASS_PUNCT => {
            w.flush(f);
            // SAFETY: `b` is ASCII.
            let piece = unsafe { core::str::from_utf8_unchecked(&bytes[i..=i]) };
            f.word(piece, WordKind::Normal, phf::hash_key(&[b]));
            i + 1
        }
        CLASS_DROP => i + 1,
        _ => {
            // SAFETY: `i` is on a char boundary: it only ever advances by
            // whole chars or whole special tokens.
            let ch = unsafe { input.get_unchecked(i..) }.chars().next().unwrap();
            let next = i + ch.len_utf8();
            let k = class_of(ch);
            if cfg.clean_text {
                if ch == '\u{FFFD}' || k & class::CONTROL != 0 {
                    return next;
                }
                if k & class::WHITESPACE != 0 {
                    w.flush(f);
                    return next;
                }
            }
            if cfg.handle_chinese_chars && k & class::CJK != 0 {
                w.flush(f);
                emit_normalized(cfg, ch, w, f);
                w.flush(f);
            } else {
                emit_normalized(cfg, ch, w, f);
            }
            next
        }
    }
}

/// The longest added token starting at byte `i` of `input` and longer than
/// `longer_than` bytes: its length and key hash. One pass over the bytes
/// gives the hash of every candidate length ([`phf::Hasher`]); the lengths
/// some token has are then probed longest first.
#[inline(never)]
fn match_added<F: WordSink>(
    added: &AddedTokens,
    input: &str,
    i: usize,
    longer_than: usize,
    f: &mut F,
) -> Option<(usize, u64)> {
    // SAFETY: `i` is on a char boundary and inside the input (see
    // `scalar_step`).
    let rest = unsafe { input.get_unchecked(i..) };
    if !added.starts_with(rest.chars().next()?) {
        return None;
    }
    let bytes = rest.as_bytes();
    let n = bytes.len().min(added.max_bytes).min(AddedTokens::MAX_BYTES);
    let mut hashes = [0u64; AddedTokens::MAX_BYTES + 1];
    let mut hs = phf::ADDED_HASHER;
    for (k, &b) in bytes[..n].iter().enumerate() {
        hs = hs.push(b);
        if (added.len_mask >> (k + 1)) & 1 != 0 {
            hashes[k + 1] = hs.hash();
        }
    }
    let mut len = n;
    while len > longer_than {
        // A token is whole characters, so a real match ends on a boundary;
        // checking keeps a chance hash match from splitting a character.
        if (added.len_mask >> len) & 1 != 0
            && rest.is_char_boundary(len)
            && f.has_added(hashes[len])
        {
            return Some((len, hashes[len]));
        }
        len -= 1;
    }
    None
}

/// Accent stripping and lowercasing of one non-ASCII character, each gated
/// by its flag, then `BertPreTokenizer` on every resulting character.
#[inline(always)]
fn emit_normalized<F: WordSink>(cfg: &TokenizerConfig, ch: char, w: &mut WordBuf, f: &mut F) {
    if !cfg.strip_accents && !cfg.lowercase {
        emit(ch, w, f);
    } else {
        for c in normalize(ch, cfg.strip_accents, cfg.lowercase).chars() {
            emit(c, w, f);
        }
    }
}

/// `BertPreTokenizer` applied to one normalized character: whitespace ends
/// the word, punctuation is a word of its own.
#[inline(always)]
fn emit<F: WordSink>(ch: char, w: &mut WordBuf, f: &mut F) {
    let (space, punct) = if ch.is_ascii() {
        // Normalization can yield ASCII (U+1FEF decomposes to '`'), and
        // BERT's ASCII punctuation is by range, not category.
        let b = ch as u8;
        (
            matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r'),
            matches!(b, 33..=47 | 58..=64 | 91..=96 | 123..=126),
        )
    } else {
        let k = class_of(ch);
        (k & class::WHITESPACE != 0, k & class::PUNCTUATION != 0)
    };
    if space {
        w.flush(f);
    } else if punct {
        w.flush(f);
        let mut tmp = [0u8; 4];
        let piece = ch.encode_utf8(&mut tmp);
        f.word(piece, WordKind::Normal, phf::hash_key(piece.as_bytes()));
    } else {
        w.push(ch, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECIALS: &[&str] = &["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];
    const BERT: TokenizerConfig = TokenizerConfig {
        lowercase: true,
        strip_accents: true,
        handle_chinese_chars: true,
        clean_text: true,
        subword_prefix: "##",
        max_word_len: 100,
        max_token_bytes: 100,
        special_tokens: SPECIALS,
        unk_token: "[UNK]",
        ascii: &AsciiTable::new(true, true, SPECIALS),
        chunk_len: 0,
        added: AddedTokens::NONE,
    };

    fn words(cfg: &TokenizerConfig, s: &str) -> Vec<(String, WordKind)> {
        let mut v = Vec::new();
        for_each_word(cfg, s, |w: &str, k: WordKind, hash: u64| {
            if k == WordKind::Normal {
                // The hash must be exactly what hashing the bytes gives.
                assert_eq!(hash, phf::hash_key(w.as_bytes()), "{w:?}");
            }
            v.push((w.to_string(), k));
        });
        v
    }

    fn plain(cfg: &TokenizerConfig, s: &str) -> Vec<String> {
        words(cfg, s).into_iter().map(|(w, _)| w).collect()
    }

    #[test]
    fn bert_defaults() {
        assert_eq!(plain(&BERT, "Café\tRÉSUMÉ\0x"), ["cafe", "resumex"]);
        assert_eq!(plain(&BERT, "a你好b"), ["a", "你", "好", "b"]);
        assert_eq!(plain(&BERT, "straße"), ["straße"]);
        assert_eq!(
            plain(&BERT, "a]b[c  d.e!"),
            ["a", "]", "b", "[", "c", "d", ".", "e", "!"]
        );
        assert_eq!(plain(&BERT, "   "), [] as [std::string::String; 0]);
        assert_eq!(plain(&BERT, ""), [] as [std::string::String; 0]);
    }

    #[test]
    fn format_and_private_use_chars_are_dropped() {
        // soft hyphen (Cf), zero-width space (Cf), BOM (Cf), private use (Co)
        assert_eq!(
            plain(&BERT, "co\u{AD}operate a\u{200B}b \u{FEFF}x \u{E000}y"),
            ["cooperate", "ab", "x", "y"]
        );
        // but tab, newline and carriage return are whitespace
        assert_eq!(plain(&BERT, "a\tb\nc\rd"), ["a", "b", "c", "d"]);
    }

    #[test]
    fn flags_off_is_identity() {
        let id = TokenizerConfig {
            lowercase: false,
            strip_accents: false,
            handle_chinese_chars: false,
            clean_text: false,
            ascii: {
                const T: AsciiTable = AsciiTable::new(false, false, SPECIALS);
                &T
            },
            ..BERT
        };
        assert_eq!(plain(&id, "Café 你好"), ["Café", "你好"]);
    }

    #[test]
    fn spacing_marks_survive_accent_stripping() {
        // Devanagari vowel sign (Mc) must be kept; only Mn is stripped.
        assert_eq!(plain(&BERT, "की"), ["की"]);
    }

    #[test]
    fn overlong_words_are_flagged() {
        let long = "x".repeat(101);
        let v = words(&BERT, &format!("ok {long} ok"));
        assert_eq!(v[0], ("ok".into(), WordKind::Normal));
        assert_eq!(v[1].1, WordKind::Overlong);
        assert_eq!(v[2], ("ok".into(), WordKind::Normal));
        let exact = "y".repeat(100);
        assert_eq!(words(&BERT, &exact), [(exact.clone(), WordKind::Normal)]);
    }

    #[test]
    fn special_tokens_match_literally_before_normalization() {
        let v = words(&BERT, "Hi[SEP]there [CLS] x[UNK]y [sep] [ CLS ]");
        let lit = |t: &str| (t.to_string(), WordKind::Literal);
        let n = |t: &str| (t.to_string(), WordKind::Normal);
        assert_eq!(
            v,
            [
                n("hi"),
                lit("[SEP]"),
                n("there"),
                lit("[CLS]"),
                n("x"),
                lit("[UNK]"),
                n("y"),
                n("["),
                n("sep"),
                n("]"),
                n("["),
                n("cls"),
                n("]"),
            ]
        );
        let none = TokenizerConfig {
            special_tokens: &[],
            ascii: {
                const T: AsciiTable = AsciiTable::new(true, true, &[]);
                &T
            },
            ..BERT
        };
        assert_eq!(words(&none, "[SEP]"), [n("["), n("sep"), n("]")]);
    }

    #[test]
    fn cjk_compatibility_ideograph_decomposes() {
        // U+F900 canonically decomposes to U+8C48.
        assert_eq!(plain(&BERT, "\u{F900}"), ["\u{8C48}"]);
    }

    /// The per-character pre-tokenizer alone: the behavior before the block
    /// path existed, used as the reference below.
    fn reference_words(cfg: &TokenizerConfig, s: &str) -> Vec<(String, WordKind, u64)> {
        let mut v = Vec::new();
        let mut f = |w: &str, k: WordKind, h: u64| v.push((w.to_string(), k, h));
        let w = &mut WordBuf::new(cfg);
        let mut i = 0;
        while i < s.len() {
            i = scalar_step(cfg, s, i, w, &mut f);
        }
        w.flush(&mut f);
        v
    }

    fn block_words(cfg: &TokenizerConfig, s: &str) -> Vec<(String, WordKind, u64)> {
        let mut v = Vec::new();
        for_each_word(cfg, s, |w: &str, k: WordKind, h: u64| {
            v.push((w.to_string(), k, h));
        });
        v
    }

    /// Overlong words carry whatever partial text and hashes were buffered;
    /// only their kind matters downstream.
    fn comparable(v: Vec<(String, WordKind, u64)>) -> Vec<(String, WordKind, u64)> {
        v.into_iter()
            .map(|(w, k, h)| match k {
                WordKind::Overlong => (String::new(), k, 0),
                _ => (w, k, h),
            })
            .collect()
    }

    #[test]
    fn classify_agrees_with_table() {
        let many: &[&str] = &["[A]", "<s>", "|x|", "madeup", "~", "é"];
        for clean in [false, true] {
            for lower in [false, true] {
                for specials in [&[][..], SPECIALS, many] {
                    let tab = AsciiTable::new(clean, lower, specials);
                    for base in [0usize, 64, 128, 192] {
                        let mut block = [0u8; BLOCK];
                        for (j, b) in block.iter_mut().enumerate() {
                            *b = (base + j) as u8;
                        }
                        let mut low = [0u8; BLOCK + 8];
                        let m = classify(&tab, &block, &mut low);
                        for (j, &c) in block.iter().enumerate() {
                            let class = tab.class[c as usize];
                            let slow = class & SPECIAL_START != 0
                                || matches!(class & CLASS_MASK, CLASS_DROP | CLASS_NON_ASCII);
                            assert_eq!(m.slow >> j & 1 != 0, slow, "slow {c} {clean} {lower}");
                            if !slow {
                                let cls = class & CLASS_MASK;
                                assert_eq!(m.word >> j & 1 != 0, cls == CLASS_WORD, "word {c}");
                                assert_eq!(m.punct >> j & 1 != 0, cls == CLASS_PUNCT, "punct {c}");
                                if cls == CLASS_WORD {
                                    assert_eq!(low[j], tab.lower[c as usize], "lower {c}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn block_path_matches_per_character_path() {
        const PIECES: &[&str] = &[
            "a", "b", "Z", "Q", "x", "7", " ", " ", "  ", "\t", "\n", "\r", "\0", "\u{7}", "\u{B}",
            "\u{7F}", ".", ",", "!", "[", "]", "#", "[UNK]", "[SEP]", "[sep]", "é", "É", "ß", "你",
            "好", "🙂", "\u{AD}", "\u{200B}", "\u{3000}", "\u{FFFD}", "hello", "World", "abcdefgh",
        ];
        let small = TokenizerConfig {
            max_word_len: 5,
            ..BERT
        };
        let flags_off = TokenizerConfig {
            lowercase: false,
            strip_accents: false,
            handle_chinese_chars: false,
            clean_text: false,
            ascii: {
                const T: AsciiTable = AsciiTable::new(false, false, SPECIALS);
                &T
            },
            ..BERT
        };
        let chunked = TokenizerConfig {
            chunk_len: BLOCK,
            ..BERT
        };
        let cfgs = [&BERT, &small, &flags_off, &chunked];
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for case in 0..30_000 {
            let len = (next() % 160) as usize;
            let mut s = String::new();
            while s.len() < len {
                // Mostly long word runs, so words cross the 64-byte blocks.
                if next() % 3 == 0 {
                    for _ in 0..(next() % 70) {
                        s.push((b'a' + (next() % 26) as u8) as char);
                    }
                } else {
                    s.push_str(PIECES[(next() % PIECES.len() as u64) as usize]);
                }
            }
            for cfg in cfgs {
                assert_eq!(
                    comparable(block_words(cfg, &s)),
                    comparable(reference_words(cfg, &s)),
                    "case {case}: {s:?}"
                );
            }
        }
    }

    #[test]
    fn fixed_length_cuts_long_words_into_pieces() {
        let cfg = TokenizerConfig {
            chunk_len: BLOCK,
            ..BERT
        };
        let n = |s: String| (s, WordKind::Normal);
        // No word is overlong: 150 characters are pieces of 64, 64 and 22.
        let long = "a".repeat(150);
        assert_eq!(
            words(&cfg, &format!("ok {long} ok")),
            [
                n("ok".into()),
                n("a".repeat(64)),
                n("a".repeat(64)),
                n("a".repeat(22)),
                n("ok".into())
            ]
        );
        // Exactly one piece's worth is one word, one more starts a second.
        assert_eq!(words(&cfg, &"b".repeat(64)), [n("b".repeat(64))]);
        assert_eq!(
            words(&cfg, &"b".repeat(65)),
            [n("b".repeat(64)), n("b".into())]
        );
        // Pieces are counted in normalized characters, not bytes, and a
        // piece boundary can fall in a non-ASCII run or between the two.
        let mixed = format!("{}{}", "x".repeat(60), "É".repeat(70));
        assert_eq!(
            words(&cfg, &mixed),
            [
                n(format!("{}{}", "x".repeat(60), "e".repeat(4))),
                n("e".repeat(64)),
                n("e".repeat(2))
            ]
        );
        // Punctuation still ends a word, so the count restarts after it.
        let split = format!("{}-{}", "c".repeat(64), "c".repeat(64));
        assert_eq!(
            words(&cfg, &split),
            [n("c".repeat(64)), n("-".into()), n("c".repeat(64))]
        );
        for s in [long.as_str(), mixed.as_str(), split.as_str()] {
            assert_eq!(block_words(&cfg, s), reference_words(&cfg, s), "{s:?}");
        }
    }

    /// A sink that knows a set of added tokens, as the model's table would.
    struct WithAdded<'a> {
        known: &'a [u64],
        out: &'a mut Vec<(String, WordKind)>,
    }

    impl WordSink for WithAdded<'_> {
        fn word(&mut self, word: &str, kind: WordKind, hash: u64) {
            match kind {
                WordKind::Normal => assert_eq!(hash, phf::hash_key(word.as_bytes()), "{word:?}"),
                WordKind::Added => assert_eq!(hash, phf::hash_added(word.as_bytes()), "{word:?}"),
                _ => {}
            }
            self.out.push((word.to_string(), kind));
        }

        fn has_added(&mut self, hash: u64) -> bool {
            self.known.contains(&hash)
        }
    }

    /// A config whose added tokens are `tokens`, and the words of each input.
    fn with_added(
        tokens: &[&str],
        specials: &'static [&'static str],
    ) -> impl Fn(&str) -> Vec<(String, WordKind)> {
        let lo = tokens
            .iter()
            .map(|t| t.chars().next().unwrap() as u32)
            .min()
            .unwrap();
        let hi = tokens
            .iter()
            .map(|t| t.chars().next().unwrap() as u32)
            .max()
            .unwrap();
        let mut bits = vec![0u64; ((hi - lo) / 64 + 1) as usize];
        let mut len_mask = 0u64;
        let mut firsts: Vec<u8> = Vec::new();
        for t in tokens {
            let d = t.chars().next().unwrap() as u32 - lo;
            bits[(d / 64) as usize] |= 1 << (d % 64);
            len_mask |= 1 << t.len();
            if !firsts.contains(&t.as_bytes()[0]) {
                firsts.push(t.as_bytes()[0]);
            }
        }
        let added = AddedTokens {
            max_bytes: tokens.iter().map(|t| t.len()).max().unwrap(),
            len_mask,
            first_lo: lo,
            first_bits: Box::leak(bits.into_boxed_slice()),
        };
        let ascii: &'static AsciiTable = Box::leak(Box::new(
            AsciiTable::new(true, true, specials).with_added_first_bytes(&firsts),
        ));
        let cfg = TokenizerConfig {
            special_tokens: specials,
            ascii,
            added,
            ..BERT
        };
        let known: Vec<u64> = tokens
            .iter()
            .map(|t| phf::hash_added(t.as_bytes()))
            .collect();
        move |s: &str| {
            let mut block = Vec::new();
            let sink = WithAdded {
                known: &known,
                out: &mut block,
            };
            for_each_word(&cfg, s, sink);
            // The per-character path alone must agree.
            let mut scalar = Vec::new();
            let mut sink = WithAdded {
                known: &known,
                out: &mut scalar,
            };
            let w = &mut WordBuf::new(&cfg);
            let mut i = 0;
            while i < s.len() {
                i = scalar_step(&cfg, s, i, w, &mut sink);
            }
            w.flush(&mut sink);
            assert_eq!(block, scalar, "{s:?}");
            block
        }
    }

    #[test]
    fn added_tokens_match_leftmost_longest_on_raw_text() {
        let words = with_added(&["一个", "一个人", "カレー", "下がり"], SPECIALS);
        let a = |t: &str| (t.to_string(), WordKind::Added);
        let n = |t: &str| (t.to_string(), WordKind::Normal);
        // The longest token at a position wins; what follows starts afresh.
        assert_eq!(words("一个人们"), [a("一个人"), n("们")]);
        assert_eq!(words("一个们"), [a("一个"), n("们")]);
        // Without a match the characters are ordinary text.
        assert_eq!(words("一们个"), [n("一"), n("们"), n("个")]);
        assert_eq!(words("一"), [n("一")]);
        // A token ends the word before it, and none continues across it.
        assert_eq!(words("abc一个def"), [n("abc"), a("一个"), n("def")]);
        // Kana are not CJK-padded: an unmatched run is one word, and a match
        // inside a run splits it. Matching is on the raw text; only the
        // text around a token is normalized (here accent-stripped).
        assert_eq!(words("カレ"), [n("カレ")]);
        assert_eq!(
            words("食べカレーです"),
            [n("食"), n("へ"), a("カレー"), n("てす")]
        );
        assert_eq!(words("下がりカレー"), [a("下がり"), a("カレー")]);
        // Leftmost first: "个人" is not a token, so nothing is skipped to
        // reach a later match.
        assert_eq!(words("个一个"), [n("个"), a("一个")]);
        // Special tokens still match, in text that has both kinds.
        assert_eq!(
            words("[CLS]一个[SEP]"),
            [
                ("[CLS]".into(), WordKind::Literal),
                a("一个"),
                ("[SEP]".into(), WordKind::Literal)
            ]
        );
        // A token that would run past the end of the input does not match.
        assert_eq!(words("x 一"), [n("x"), n("一")]);
    }

    #[test]
    fn longest_literal_wins_between_special_and_added() {
        // Both kinds can begin with the same byte.
        static SP: &[&str] = &["<a>"];
        let words = with_added(&["<a>b", "<"], SP);
        let a = |t: &str| (t.to_string(), WordKind::Added);
        assert_eq!(words("<a>b"), [a("<a>b")]);
        assert_eq!(
            words("<a>c"),
            [
                ("<a>".into(), WordKind::Literal),
                ("c".into(), WordKind::Normal)
            ]
        );
        assert_eq!(words("<x"), [a("<"), ("x".into(), WordKind::Normal)]);
    }
}
