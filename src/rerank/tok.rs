//! Compact SentencePiece-style Unigram tokenizer for XLM-R `tokenizer.json`.
//!
//! `tokenizers` 1.0 stores the Unigram vocabulary as a trie of `AHashMap`
//! nodes: the 250k-token XLM-R vocabulary (mmarco, gte-multilingual) expands
//! to 250–300 MB of RSS — more than the model weights. This module parses the
//! same `tokenizer.json` into one flat byte trie (sorted edges in three
//! parallel `Vec`s, one `u32` offset per node) and runs the same pipeline as
//! `tokenizers`:
//!
//!   * SentencePiece `precompiled_charsmap` normalization (grapheme first,
//!     then per-char fallback), via the `spm_precompiled` crate;
//!   * added-token carving (`<s>`, `<pad>`, `</s>`, `<unk>`, `<mask>`);
//!   * whitespace split + `▁` metaspace prefixing;
//!   * Unigram Viterbi segmentation with `unk` penalty `min_score - 10` and
//!     fused unknown runs;
//!   * the pair template `<s> A </s> </s> B </s>` and `LongestFirst`
//!     truncation to `max_length` tokens (specials included).
//!
//! Output ids are identical to `tokenizers` (see the parity tests). Only the
//! exact shape used by XLM-R rerankers is accepted; anything else returns an
//! error and the caller falls back to the `tokenizers` crate.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use serde::Deserialize;
use unicode_segmentation::UnicodeSegmentation;

const NO_TOKEN: u32 = u32::MAX;
const NO_EDGE: u32 = u32::MAX;
/// Unigram's unknown-token penalty (`min_score - 10.0` in `tokenizers`).
const UNK_PENALTY: f64 = 10.0;

#[derive(Deserialize)]
struct TokFile {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    normalizer: serde_json::Value,
    pre_tokenizer: serde_json::Value,
    post_processor: serde_json::Value,
    model: ModelJson,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct ModelJson {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    unk_id: Option<u32>,
    #[serde(default)]
    byte_fallback: bool,
    vocab: Vec<(String, f64)>,
}

/// Flat-trie Unigram tokenizer built from an XLM-R `tokenizer.json`.
pub struct FastTokenizer {
    precompiled: spm_precompiled::Precompiled,
    /// `node_off[n]` = `(first edge, end edge)` of node `n`'s children in the
    /// flat edge arrays; `(0, 0)` for leaves.
    node_off: Vec<(u32, u32)>,
    edge_ch: Vec<u8>,
    edge_child: Vec<u32>,
    edge_tok: Vec<u32>,
    scores: Vec<f64>,
    min_score: f64,
    unk_id: u32,
    added: Vec<(String, u32)>,
    /// Ids around the pair template: `s0 A s1 s2 B s3`.
    pair_specials: [u32; 4],
}

impl FastTokenizer {
    /// Parse `tokenizer.json`. Fails if the file is not the XLM-R Unigram shape.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Parse the JSON text of a `tokenizer.json`.
    pub fn from_json(raw: &str) -> Result<Self> {
        let file: TokFile = serde_json::from_str(raw).context("parse tokenizer.json")?;

        // ---- shape checks ----
        if file.model.kind != "Unigram" {
            bail!(
                "fast tokenizer: model type {} is not Unigram",
                file.model.kind
            );
        }
        if file.model.byte_fallback {
            bail!("fast tokenizer: byte_fallback Unigram is not supported");
        }
        let unk_id = file
            .model
            .unk_id
            .ok_or_else(|| anyhow!("fast tokenizer: Unigram has no unk_id"))?;
        if unk_id as usize >= file.model.vocab.len() {
            bail!("fast tokenizer: unk_id {unk_id} out of range");
        }

        // Normalizer: Precompiled charsmap, base64.
        if file.normalizer.get("type").and_then(|v| v.as_str()) != Some("Precompiled") {
            bail!("fast tokenizer: normalizer is not Precompiled");
        }
        let charsmap_b64 = file
            .normalizer
            .get("precompiled_charsmap")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("fast tokenizer: no precompiled_charsmap"))?;
        let charsmap = base64::engine::general_purpose::STANDARD
            .decode(charsmap_b64)
            .map_err(|e| anyhow!("fast tokenizer: charsmap base64: {e}"))?;
        let precompiled = spm_precompiled::Precompiled::from(&charsmap)
            .map_err(|e| anyhow!("fast tokenizer: charsmap: {e}"))?;

        // Pre-tokenizer: Sequence[WhitespaceSplit, Metaspace("▁", always, split)].
        let pre = &file.pre_tokenizer;
        if pre.get("type").and_then(|v| v.as_str()) != Some("Sequence") {
            bail!("fast tokenizer: pre_tokenizer is not a Sequence");
        }
        let members = pre
            .get("pretokenizers")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("fast tokenizer: pre_tokenizer has no members"))?;
        if members.len() != 2
            || members[0].get("type").and_then(|v| v.as_str()) != Some("WhitespaceSplit")
            || members[1].get("type").and_then(|v| v.as_str()) != Some("Metaspace")
            || members[1].get("replacement").and_then(|v| v.as_str()) != Some("▁")
            || members[1].get("prepend_scheme").and_then(|v| v.as_str()) != Some("always")
            || members[1].get("split").and_then(|v| v.as_bool()) != Some(true)
        {
            bail!("fast tokenizer: unsupported pre_tokenizer shape");
        }

        // Post-processor: TemplateProcessing <s> A </s> / <s> A </s> </s> B </s>.
        let pp = &file.post_processor;
        if pp.get("type").and_then(|v| v.as_str()) != Some("TemplateProcessing") {
            bail!("fast tokenizer: post_processor is not TemplateProcessing");
        }
        let special_tokens = pp
            .get("special_tokens")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("fast tokenizer: no special_tokens in post_processor"))?;
        let resolve = |entry: &serde_json::Value| -> Result<u32> {
            let name = entry
                .get("SpecialToken")
                .and_then(|v| v.get("id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("fast tokenizer: bad template entry"))?;
            let ids = special_tokens
                .get(name)
                .and_then(|v| v.get("ids"))
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("fast tokenizer: special token {name:?} has no ids"))?;
            if ids.len() != 1 {
                bail!("fast tokenizer: special token {name:?} must map to one id");
            }
            ids[0]
                .as_u64()
                .map(|x| x as u32)
                .ok_or_else(|| anyhow!("fast tokenizer: bad special id"))
        };
        let is_seq = |e: &serde_json::Value, name: &str| -> bool {
            e.get("Sequence")
                .and_then(|v| v.get("id"))
                .and_then(|v| v.as_str())
                == Some(name)
        };
        let single = pp
            .get("single")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("fast tokenizer: no single template"))?;
        let pair = pp
            .get("pair")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("fast tokenizer: no pair template"))?;
        if single.len() != 3 || !is_seq(&single[1], "A") {
            bail!("fast tokenizer: unsupported single template");
        }
        if pair.len() != 6 || !is_seq(&pair[1], "A") || !is_seq(&pair[4], "B") {
            bail!("fast tokenizer: unsupported pair template");
        }
        let pair_specials = [
            resolve(&pair[0])?,
            resolve(&pair[2])?,
            resolve(&pair[3])?,
            resolve(&pair[5])?,
        ];

        let added: Vec<(String, u32)> = file
            .added_tokens
            .iter()
            .filter(|t| !t.content.is_empty())
            .map(|t| (t.content.clone(), t.id))
            .collect();

        // ---- flat trie ----
        let vocab = file.model.vocab;
        let n_tok = vocab.len();
        let mut scores = vec![0f64; n_tok];
        let mut min_score = f64::INFINITY;
        let mut keys: Vec<(Vec<u8>, u32)> = Vec::with_capacity(n_tok);
        for (id, (tok, score)) in vocab.into_iter().enumerate() {
            if tok.is_empty() {
                bail!("fast tokenizer: empty vocabulary entry at id {id}");
            }
            scores[id] = score;
            if score < min_score {
                min_score = score;
            }
            keys.push((tok.into_bytes(), id as u32));
        }
        keys.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if keys.windows(2).any(|w| w[0].0 == w[1].0) {
            bail!("fast tokenizer: duplicate vocabulary entry");
        }

        let mut node_off: Vec<(u32, u32)> = vec![(0, 0)];
        let mut edge_ch: Vec<u8> = Vec::new();
        let mut edge_child: Vec<u32> = Vec::new();
        let mut edge_tok: Vec<u32> = Vec::new();
        build_node(
            0,
            &keys,
            0,
            keys.len(),
            0,
            &mut node_off,
            &mut edge_ch,
            &mut edge_child,
            &mut edge_tok,
        );

        Ok(Self {
            precompiled,
            node_off,
            edge_ch,
            edge_child,
            edge_tok,
            scores,
            min_score,
            unk_id,
            added,
            pair_specials,
        })
    }

    /// Approximate resident size of the tokenizer tables (bytes).
    #[cfg(test)]
    pub fn table_bytes(&self) -> usize {
        self.node_off.len() * 8
            + self.edge_ch.len()
            + self.edge_child.len() * 4
            + self.edge_tok.len() * 4
            + self.scores.len() * 8
            + self.added.iter().map(|(s, _)| s.len() + 4).sum::<usize>()
    }

    /// Number of trie nodes (for diagnostics).
    #[cfg(test)]
    pub fn trie_nodes(&self) -> usize {
        self.node_off.len()
    }

    /// Tokenize one text (no special tokens added), appending ids to `out`.
    pub fn encode_text(&self, text: &str, out: &mut Vec<u32>) {
        let mut best: Vec<(f64, u32, u32)> = Vec::new();
        let mut piece = String::new();
        let mut spans: Vec<usize> = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // Earliest added-token match from `pos` (longest on equal start).
            let mut hit: Option<(usize, usize, u32)> = None;
            for (lit, id) in &self.added {
                if let Some(rel) = text[pos..].find(lit.as_str()) {
                    let st = pos + rel;
                    let en = st + lit.len();
                    match hit {
                        Some((bs, be, _)) if (bs, be) <= (st, en) => {}
                        _ => hit = Some((st, en, *id)),
                    }
                }
            }
            let (chunk_end, special) = match hit {
                Some((st, en, id)) => (st, Some((en, id))),
                None => (text.len(), None),
            };
            if chunk_end > pos {
                self.encode_chunk(
                    &text[pos..chunk_end],
                    &mut piece,
                    &mut spans,
                    &mut best,
                    out,
                );
            }
            match special {
                Some((en, id)) => {
                    out.push(id);
                    pos = en;
                }
                None => break,
            }
        }
    }

    /// Normalize + metaspace + Viterbi for a chunk that contains no added tokens.
    fn encode_chunk(
        &self,
        chunk: &str,
        piece: &mut String,
        spans: &mut Vec<usize>,
        best: &mut Vec<(f64, u32, u32)>,
        out: &mut Vec<u32>,
    ) {
        let normalized = self.normalize(chunk);
        // WhitespaceSplit + Metaspace(prepend=always, split): every run of
        // Unicode whitespace is dropped and each word becomes "▁word".
        piece.clear();
        piece.reserve(normalized.len() + 16);
        for word in normalized.split(char::is_whitespace) {
            if word.is_empty() {
                continue;
            }
            if !word.starts_with('▁') {
                piece.push('▁');
            }
            piece.push_str(word);
        }
        if piece.is_empty() {
            return;
        }
        // Split(▁, MergedWithNext): each span starts at a delimiter.
        spans.clear();
        spans.extend(piece.match_indices('▁').map(|(i, _)| i));
        if spans.first().copied() != Some(0) {
            // A leading chunk without a delimiter cannot happen after the
            // prefixing above, but keep the whole text as one span if it does.
            spans.insert(0, 0);
        }
        for k in 0..spans.len() {
            let s = spans[k];
            let e = spans.get(k + 1).copied().unwrap_or(piece.len());
            self.viterbi(&piece[s..e], best, out);
        }
    }

    /// SentencePiece `precompiled_charsmap` normalization, identical to
    /// `tokenizers`' `Precompiled` normalizer.
    fn normalize<'a>(&self, input: &'a str) -> Cow<'a, str> {
        let mut transformed: Option<String> = None;
        for (g_idx, grapheme) in input.grapheme_indices(true) {
            if grapheme.len() < 6 {
                if let Some(replacement) = self.precompiled.transform(grapheme) {
                    let s = transformed.get_or_insert_with(|| {
                        let mut s = String::with_capacity(input.len());
                        s.push_str(&input[..g_idx]);
                        s
                    });
                    s.push_str(replacement);
                    continue;
                }
            }
            for (c_idx, character) in grapheme.char_indices() {
                if let Some(replacement) = self
                    .precompiled
                    .transform(&grapheme[c_idx..c_idx + character.len_utf8()])
                {
                    let s = transformed.get_or_insert_with(|| {
                        let mut s = String::with_capacity(input.len());
                        s.push_str(&input[..g_idx + c_idx]);
                        s
                    });
                    s.push_str(replacement);
                } else if let Some(t) = transformed.as_mut() {
                    t.push(character);
                }
            }
        }
        match transformed {
            Some(s) => Cow::Owned(s),
            None => Cow::Borrowed(input),
        }
    }

    /// Unigram best-path segmentation of one span (which starts with `▁`).
    fn viterbi(&self, span: &str, best: &mut Vec<(f64, u32, u32)>, out: &mut Vec<u32>) {
        let bytes = span.as_bytes();
        let n = bytes.len();
        best.clear();
        best.resize(n + 1, (f64::NEG_INFINITY, NO_EDGE, 0));
        best[0] = (0.0, 0, 0);
        let unk_score = self.min_score - UNK_PENALTY;

        let mut pos = 0usize;
        while pos < n {
            let ch_len = span[pos..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            let base = best[pos].0;
            let mut has_single = false;
            let mut node = 0u32;
            let mut p = pos;
            while p < n {
                let (off, end) = self.node_off[node as usize];
                if off == end {
                    break;
                }
                let b = bytes[p];
                let mut e = off;
                while e < end && self.edge_ch[e as usize] < b {
                    e += 1;
                }
                if e >= end || self.edge_ch[e as usize] != b {
                    break;
                }
                p += 1;
                let tok = self.edge_tok[e as usize];
                if tok != NO_TOKEN {
                    let cand = base + self.scores[tok as usize];
                    let slot = &mut best[p];
                    if slot.1 == NO_EDGE || cand > slot.0 {
                        *slot = (cand, pos as u32, tok);
                    }
                    if p - pos == ch_len {
                        has_single = true;
                    }
                }
                node = self.edge_child[e as usize];
            }
            if !has_single {
                let end = pos + ch_len;
                let cand = base + unk_score;
                let slot = &mut best[end];
                if slot.1 == NO_EDGE || cand > slot.0 {
                    *slot = (cand, pos as u32, self.unk_id);
                }
            }
            pos += ch_len;
        }

        // Backtrack; consecutive unknown pieces fuse into one unk token.
        let mut end = n;
        let mut rev: Vec<(u32, u32)> = Vec::new();
        while end > 0 {
            let (_, st, id) = best[end];
            if st == NO_EDGE {
                // Unreachable only if `unk_id` were missing; emit unk for the tail.
                rev.push((0, self.unk_id));
                break;
            }
            rev.push((st, id));
            end = st as usize;
        }
        let mut prev_unk = false;
        for &(_, id) in rev.iter().rev() {
            if id == self.unk_id {
                if !prev_unk {
                    out.push(id);
                }
                prev_unk = true;
            } else {
                out.push(id);
                prev_unk = false;
            }
        }
    }

    /// Encode a `(query, doc)` pair the way `Reranker::encode` needs it:
    /// `<s> A </s> </s> B </s>` truncated to `max_length` tokens (specials
    /// included, `LongestFirst`, from the right).
    pub fn encode_pair(&self, a: &str, b: &str, max_length: usize) -> Vec<u32> {
        let mut ida = Vec::new();
        let mut idb = Vec::new();
        self.encode_text(a, &mut ida);
        self.encode_text(b, &mut idb);
        let n_special = self.pair_specials.len();
        let limit = max_length.saturating_sub(n_special);
        if limit == 0 {
            return Vec::new();
        }
        let (na, nb) = truncate_pair_lengths(ida.len(), idb.len(), limit);
        ida.truncate(na);
        idb.truncate(nb);
        let mut out = Vec::with_capacity(n_special + ida.len() + idb.len());
        out.push(self.pair_specials[0]);
        out.extend_from_slice(&ida);
        out.push(self.pair_specials[1]);
        out.push(self.pair_specials[2]);
        out.extend_from_slice(&idb);
        out.push(self.pair_specials[3]);
        out
    }
}

/// `tokenizers`' `TruncationStrategy::LongestFirst` pair truncation: returns
/// the lengths `(a, b)` that fit `limit` tokens.
fn truncate_pair_lengths(n1: usize, n2: usize, limit: usize) -> (usize, usize) {
    if n1 + n2 <= limit {
        return (n1, n2);
    }
    let mut n1 = n1;
    let mut n2 = n2;
    let mut swap = false;
    if n1 > n2 {
        swap = true;
        std::mem::swap(&mut n1, &mut n2);
    }
    if n1 > limit {
        n2 = n1;
    } else {
        n2 = n1.max(limit - n1);
    }
    if n1 + n2 > limit {
        n1 = limit / 2;
        n2 = n1 + limit % 2;
    }
    if swap {
        std::mem::swap(&mut n1, &mut n2);
    }
    (n1, n2)
}

/// Preorder build of the flat trie for the sorted `keys[lo..hi]` (all sharing
/// the prefix of length `depth`). A node's edges are pushed contiguously
/// before its children are built. `tok` on an edge is the id of the key that
/// ends at the child node.
#[allow(clippy::too_many_arguments)]
fn build_node(
    nid: u32,
    keys: &[(Vec<u8>, u32)],
    lo: usize,
    hi: usize,
    depth: usize,
    node_off: &mut Vec<(u32, u32)>,
    edge_ch: &mut Vec<u8>,
    edge_child: &mut Vec<u32>,
    edge_tok: &mut Vec<u32>,
) {
    // The key equal to the node's own prefix (if any) is the shortest one.
    let mut i = lo;
    if i < hi && keys[i].0.len() == depth {
        i += 1;
    }
    if i >= hi {
        return;
    }
    // Collect the child groups (byte → [from, to)) for this node.
    let mut groups: Vec<(u8, usize, usize)> = Vec::new();
    while i < hi {
        let b = keys[i].0[depth];
        let mut j = i + 1;
        while j < hi && keys[j].0[depth] == b {
            j += 1;
        }
        groups.push((b, i, j));
        i = j;
    }
    let first_child = node_off.len() as u32;
    let start = edge_ch.len() as u32;
    node_off[nid as usize] = (start, start + groups.len() as u32);
    for (k, &(b, from, _)) in groups.iter().enumerate() {
        node_off.push((0, 0));
        let tok = if keys[from].0.len() == depth + 1 {
            keys[from].1
        } else {
            NO_TOKEN
        };
        edge_ch.push(b);
        edge_child.push(first_child + k as u32);
        edge_tok.push(tok);
    }
    for (k, &(_, from, to)) in groups.iter().enumerate() {
        build_node(
            first_child + k as u32,
            keys,
            from,
            to,
            depth + 1,
            node_off,
            edge_ch,
            edge_child,
            edge_tok,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_tokenizer() -> Option<std::path::PathBuf> {
        let p = crate::rerank::models_dir().join("mmarco-mMiniLMv2-L12/tokenizer.json");
        p.exists().then_some(p)
    }

    #[test]
    fn truncation_matches_tokenizers_rules() {
        // Fits: untouched.
        assert_eq!(truncate_pair_lengths(3, 4, 10), (3, 4));
        // Only B is too long: A stays, B gets the rest.
        assert_eq!(truncate_pair_lengths(2, 20, 10), (2, 8));
        // Only A is too long.
        assert_eq!(truncate_pair_lengths(20, 2, 10), (8, 2));
        // Both are too long: split evenly, the second sequence gets the odd token.
        assert_eq!(truncate_pair_lengths(20, 30, 11), (5, 6));
        // The shorter side is still too long: both end up at limit / 2.
        assert_eq!(truncate_pair_lengths(12, 14, 10), (5, 5));
    }

    #[test]
    fn special_tokens_are_carved_out() {
        let Some(path) = model_tokenizer() else {
            eprintln!("skip: mmarco tokenizer not downloaded");
            return;
        };
        let tok = FastTokenizer::from_file(&path).unwrap();
        let mut ids = Vec::new();
        tok.encode_text("hi <s> there", &mut ids);
        assert_eq!(ids.len(), 3, "hi / <s> / there: {ids:?}");
        assert_eq!(ids[1], 0, "<s> should keep its id 0: {ids:?}");
        let mut small = vec![];
        tok.encode_text("ok", &mut small);
        assert_eq!(small.len(), 1);
        let mut with_mask = vec![];
        tok.encode_text("ok<mask>", &mut with_mask);
        assert_eq!(with_mask, vec![small[0], 250001]);
    }

    /// Token-for-token parity with the `tokenizers` crate on mixed RU/EN text.
    #[test]
    fn parity_with_tokenizers() {
        let Some(path) = model_tokenizer() else {
            eprintln!("skip: mmarco tokenizer not downloaded");
            return;
        };
        let fast = FastTokenizer::from_file(&path).unwrap();
        let reference = tokenizers::from_file(&path).unwrap();
        let options = tokenizers::EncodeOptions::default()
            .without_padding()
            .with_truncation(tokenizers::TruncationParams::new(512));

        let texts = [
            "what is dependency injection in python",
            "что такое dependency injection в Python и зачем она нужна?",
            "Москва — столица России. 2026 год: 12 345,67 ₽ / $100 / 50%",
            "  leading   and\ttrailing\n\nwhitespace\treated  as   one  ",
            "emoji 😀🚀 and CJK 日本語 and combining e\u{0301} and ﬁ ligature",
            "ＦＵＬＬＷＩＤＴＨ　ｓｐａｃｅｓ　１２３",
            "literal <s> special </s> tokens <mask> inside <pad> text <unk>",
            "a",
            "",
            "   ",
            "supercalifragilisticexpialidocious antidisestablishmentarianism",
            "Очень длинное предложение, которое содержит слова на русском и English языках, числа 1234567890, знаки препинания: !?.,;:-()[]{}\"'«»…—– и повторяется. ",
            "def f(x):\n    return x ** 2  # комментарий\n\nclass A:\n    pass\n",
            "https://example.com/path?query=1&b=2#frag",
        ];
        let mut long_doc = String::new();
        for i in 0..40 {
            long_doc.push_str(
                format!(
                    "Параграф {i}: нейросетевой реранкер переупорядочивает результаты поиска. "
                )
                .as_str(),
            );
        }
        let docs: Vec<String> = texts
            .iter()
            .map(|t| t.to_string())
            .chain([long_doc.clone(), "short doc".to_string()])
            .collect();

        let pairs: Vec<(String, String)> = texts
            .iter()
            .flat_map(|q| docs.iter().map(move |d| (q.to_string(), d.clone())))
            .collect();

        let mut checked = 0usize;
        for (q, d) in &pairs {
            let got = fast.encode_pair(q, d, 512);
            let want = reference
                .encode(vec![(q.clone(), d.clone())], &options)
                .wait()
                .unwrap();
            let want_ids = want[0].ids().to_vec();
            assert_eq!(
                got,
                want_ids,
                "token mismatch for query {q:?} doc {:?}:\n fast={got:?}\n ref ={want_ids:?}",
                &d[..d.len().min(80)]
            );
            checked += 1;
        }
        assert!(checked >= 150);

        // Truncation parity: a long query against a long document.
        let long_q = "query ".repeat(400);
        let got = fast.encode_pair(&long_q, &long_doc, 512);
        let want = reference
            .encode(vec![(long_q.clone(), long_doc.clone())], &options)
            .wait()
            .unwrap();
        assert_eq!(got.len(), 512);
        assert_eq!(got, want[0].ids());
        // And the reverse (short query, long doc) must keep the trailing </s>.
        let got = fast.encode_pair("что такое rAG?", &long_doc, 512);
        let want = reference
            .encode(
                vec![("что такое rAG?".to_string(), long_doc.clone())],
                &options,
            )
            .wait()
            .unwrap();
        assert_eq!(got.len(), 512);
        assert_eq!(got.last().copied(), Some(2), "pair must end with </s>");
        assert_eq!(got, want[0].ids());
    }

    #[test]
    #[ignore]
    fn mem_profile() {
        fn rss_mb() -> f64 {
            let out = std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                .output()
                .unwrap();
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0)
                / 1024.0
        }
        let Some(path) = model_tokenizer() else {
            eprintln!("skip: mmarco tokenizer not downloaded");
            return;
        };
        let base = rss_mb();
        let t0 = std::time::Instant::now();
        let fast = FastTokenizer::from_file(&path).unwrap();
        println!(
            "fast tokenizer: {:.0} ms, rss {:.1} -> {:.1} MB, tables ~{:.1} MB, nodes {}",
            t0.elapsed().as_millis(),
            base,
            rss_mb(),
            fast.table_bytes() as f64 / 1e6,
            fast.trie_nodes()
        );
        let mut ids = vec![];
        let t1 = std::time::Instant::now();
        for _ in 0..100 {
            ids = fast.encode_pair("что такое dependency injection", "Dependency injection — это паттерн проектирования, при котором объекты получают зависимости извне. In Python it is often done with constructor arguments or frameworks like FastAPI.", 512);
        }
        println!(
            "100 pairs: {:.2} ms ({} ids)",
            t1.elapsed().as_secs_f64() * 1000.0,
            ids.len()
        );
        drop(fast);
        let m1 = rss_mb();
        let t2 = std::time::Instant::now();
        let _slow = tokenizers::from_file(&path).unwrap();
        println!(
            "tokenizers crate: {:.0} ms, rss {:.1} -> {:.1} MB",
            t2.elapsed().as_millis(),
            m1,
            rss_mb()
        );
    }
}
