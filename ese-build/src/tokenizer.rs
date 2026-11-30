//! Reads the parts of `tokenizer.json` the runtime needs and rejects
//! tokenizers the runtime cannot reproduce.

use std::{fmt, path::Path};

use serde_json::Value;

use crate::{Error, read_json};

/// Tokenizer pipelines the runtime knows how to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenizerFamily {
    /// `BertNormalizer` + `BertPreTokenizer` (optionally followed by
    /// `FixedLength`) + `WordPiece`.
    BertWordPiece,
}

impl fmt::Display for TokenizerFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerFamily::BertWordPiece => f.write_str("bert-wordpiece"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Spec {
    pub family: TokenizerFamily,
    pub lowercase: bool,
    pub strip_accents: bool,
    pub handle_chinese_chars: bool,
    pub clean_text: bool,
    pub subword_prefix: String,
    pub max_word_len: usize,
    pub unk_token: String,
    pub unk_id: usize,
    /// `(token, id)` for every vocabulary entry.
    pub vocab: Vec<(String, usize)>,
    /// Contents of `added_tokens` entries flagged `special`.
    pub special_tokens: Vec<String>,
    /// `(content, id)` of the `added_tokens` entries that are not special
    /// and are matched on the raw input (`normalized: false`).
    pub added: Vec<(String, usize)>,
    /// Length of a `FixedLength` pre-tokenizer after `BertPreTokenizer`;
    /// 0 when there is none.
    pub chunk_len: usize,
}

impl Spec {
    /// Number of token ids, and so of embedding rows: the vocabulary plus
    /// the added tokens that are not vocabulary entries.
    pub fn num_ids(&self) -> usize {
        let v = self.vocab.len();
        v + self.added.iter().filter(|(_, id)| *id >= v).count()
    }

    /// Every lookup key with the id of its row: the vocabulary under its own
    /// text, each added token under [`ese::phf::ADDED_PREFIX`] and its text.
    pub fn keys(&self) -> Vec<(Vec<u8>, usize)> {
        let vocab = self
            .vocab
            .iter()
            .map(|(t, id)| (t.as_bytes().to_vec(), *id));
        let added = self.added.iter().map(|(t, id)| {
            let mut key = vec![ese::phf::ADDED_PREFIX];
            key.extend_from_slice(t.as_bytes());
            (key, *id)
        });
        vocab.chain(added).collect()
    }
}

pub(crate) fn parse(path: &Path) -> Result<Spec, Error> {
    let tk = read_json(path)?;

    // Normalizer: absent means identity; otherwise it must be a BertNormalizer,
    // possibly wrapped in a single-element Sequence.
    let (lowercase, strip_accents, handle_chinese_chars, clean_text) = match &tk["normalizer"] {
        Value::Null => (false, false, false, false),
        n => {
            let n = unwrap_sequence(n, "normalizers");
            match n["type"].as_str() {
                Some("BertNormalizer") => {
                    let lowercase = n["lowercase"].as_bool().unwrap_or(true);
                    // tokenizers: strip_accents.unwrap_or(lowercase)
                    let strip = n["strip_accents"].as_bool().unwrap_or(lowercase);
                    let cjk = n["handle_chinese_chars"].as_bool().unwrap_or(true);
                    let clean = n["clean_text"].as_bool().unwrap_or(true);
                    (lowercase, strip, cjk, clean)
                }
                other => {
                    return Err(Error::UnsupportedTokenizer(format!(
                        "normalizer `{}` (only BertNormalizer is supported)",
                        other.unwrap_or("?")
                    )));
                }
            }
        }
    };

    // BertPreTokenizer, alone or in a Sequence, where a FixedLength may
    // follow it.
    let pre = &tk["pre_tokenizer"];
    let steps: Vec<&Value> = match (pre["type"].as_str(), pre["pretokenizers"].as_array()) {
        (Some("Sequence"), Some(steps)) => steps.iter().collect(),
        _ => vec![pre],
    };
    let ty = |v: &Value| v["type"].as_str().unwrap_or("none").to_string();
    let chunk_len = match steps.as_slice() {
        [bert] if ty(bert) == "BertPreTokenizer" => 0,
        [bert, fixed] if ty(bert) == "BertPreTokenizer" && ty(fixed) == "FixedLength" => {
            // tokenizers' own default length is 5.
            fixed["length"].as_u64().unwrap_or(5) as usize
        }
        other => {
            let found: Vec<String> = other.iter().map(|v| ty(v)).collect();
            return Err(Error::UnsupportedTokenizer(format!(
                "pre_tokenizer `{}` (only BertPreTokenizer, optionally followed by FixedLength, is supported)",
                found.join(" + ")
            )));
        }
    };

    let model = &tk["model"];
    match model["type"].as_str() {
        Some("WordPiece") => {}
        other => {
            return Err(Error::UnsupportedTokenizer(format!(
                "model `{}` (only WordPiece is supported)",
                other.unwrap_or("?")
            )));
        }
    }
    let subword_prefix = model["continuing_subword_prefix"]
        .as_str()
        .unwrap_or("##")
        .to_string();
    let max_word_len = model["max_input_chars_per_word"].as_u64().unwrap_or(100) as usize;
    // The runtime cuts words while buffering them: a piece must fit the word
    // buffer (so be no longer than a word may be) and be no shorter than the
    // blocks the ASCII path handles whole.
    if chunk_len != 0 && !(ese::pretokenizer::BLOCK..=max_word_len).contains(&chunk_len) {
        return Err(Error::UnsupportedTokenizer(format!(
            "FixedLength pre-tokenizer of length {chunk_len} (supported from {} up to max_input_chars_per_word, {max_word_len})",
            ese::pretokenizer::BLOCK
        )));
    }
    let unk_token = model["unk_token"].as_str().unwrap_or("[UNK]").to_string();

    let vocab_obj = model["vocab"]
        .as_object()
        .ok_or_else(|| Error::UnsupportedTokenizer("WordPiece model has no vocab map".into()))?;
    let mut vocab: Vec<(String, usize)> = Vec::with_capacity(vocab_obj.len());
    for (token, id) in vocab_obj {
        let id = id
            .as_u64()
            .ok_or_else(|| Error::Invalid(format!("vocab id for {token:?} is not an integer")))?;
        vocab.push((token.clone(), id as usize));
    }
    vocab.sort_by_key(|(_, id)| *id);

    let unk_id = vocab
        .iter()
        .find(|(t, _)| *t == unk_token)
        .map(|(_, id)| *id)
        .ok_or_else(|| {
            Error::UnsupportedTokenizer(format!("unk_token {unk_token:?} is not in the vocabulary"))
        })?;

    // Added tokens are matched literally on the raw input at runtime, which
    // is exactly what `tokenizers` does for a token with `normalized: false`,
    // special or not. Some exports flag `[PAD]` as normalized, single-word
    // and stripped; `tokenizers` then also matches it in lowercase and only
    // at word boundaries. The raw match covers the realistic form, so those
    // are accepted with a warning. A non-special token gets no such leeway:
    // it is ordinary text (a multilingual model's CJK words, say), so it is
    // only accepted when the raw match is exact.
    let mut special_tokens = Vec::new();
    let mut added: Vec<(String, usize)> = Vec::new();
    let mut approximated = Vec::new();
    for t in tk["added_tokens"].as_array().into_iter().flatten() {
        let content = t["content"].as_str().unwrap_or("").to_string();
        if content.is_empty() {
            continue;
        }
        let flag = |k: &str| t[k].as_bool().unwrap_or(false);
        let special = flag("special");
        let normalized = t["normalized"].as_bool().unwrap_or(!special);
        if !special {
            if normalized || flag("single_word") || flag("lstrip") || flag("rstrip") {
                return Err(Error::UnsupportedTokenizer(format!(
                    "non-special added token {content:?} is normalized, single_word or stripped; \
                     only non-special added tokens matched literally (`normalized: false`) are supported"
                )));
            }
            if content.len() > ese::pretokenizer::AddedTokens::MAX_BYTES {
                return Err(Error::UnsupportedTokenizer(format!(
                    "added token {content:?} is {} bytes long; at most {} are supported",
                    content.len(),
                    ese::pretokenizer::AddedTokens::MAX_BYTES
                )));
            }
            let id = t["id"].as_u64().ok_or_else(|| {
                Error::Invalid(format!("added token {content:?} has no integer id"))
            })? as usize;
            added.push((content, id));
            continue;
        }
        if normalized || flag("single_word") || flag("lstrip") || flag("rstrip") {
            approximated.push(content.clone());
        }
        special_tokens.push(content);
    }
    if !approximated.is_empty() {
        println!(
            "cargo:warning=ese-build: special tokens {approximated:?} are flagged normalized/single_word/stripped; \
             they are matched literally and case-sensitively, which differs from `tokenizers` only for \
             lowercase or mid-word occurrences"
        );
    }

    Ok(Spec {
        family: TokenizerFamily::BertWordPiece,
        lowercase,
        strip_accents,
        handle_chinese_chars,
        clean_text,
        subword_prefix,
        max_word_len,
        unk_token,
        unk_id,
        vocab,
        special_tokens,
        added,
        chunk_len,
    })
}

/// A `Sequence` wrapping exactly one component is treated as that component.
fn unwrap_sequence<'a>(v: &'a Value, key: &str) -> &'a Value {
    if v["type"].as_str() == Some("Sequence")
        && let Some([only]) = v[key].as_array().map(Vec::as_slice)
    {
        return only;
    }
    v
}
