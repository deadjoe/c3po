//! Deterministic content integrity verification.
//!
//! The reference implementation sampled randomly (unseeded) and therefore
//! produced a different score on every run. This version is fully
//! deterministic: samples are chosen by even spacing, so the same input always
//! yields the same report, and it costs two linear passes plus a bounded
//! inverted index instead of re-scanning the whole output several times.

use crate::engine::WS;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct VerifyOptions {
    /// Maximum number of original paragraphs used as similarity probes.
    pub probes: usize,
    /// Maximum number of processed paragraphs put into the similarity index.
    pub index_paragraphs: usize,
    /// Maximum postings kept per indexed word.
    pub max_postings: usize,
    /// Fraction of the input the converter reported removing, `0.0 ..= 1.0`.
    ///
    /// A document that is mostly menu blocks legitimately loses most of its
    /// bytes, so a low length ratio is only a failure signal when the
    /// converter claims to have removed little.
    pub removed_ratio: f64,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            probes: 64,
            index_paragraphs: 8192,
            max_postings: 32,
            removed_ratio: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyReport {
    pub passed: bool,
    pub score: f64,
    pub paragraph_ratio: f64,
    pub length_ratio: f64,
    pub keyword_retention: f64,
    pub sampled_similarity: f64,
    pub paragraphs_in: u64,
    pub paragraphs_out: u64,
}

impl VerifyReport {
    pub fn render(&self) -> String {
        format!(
            "Content integrity score: {:.2}%\n\
             - Paragraph retention ratio: {:.2} (ideal: 0.5-1.5)\n\
             - Content length ratio: {:.2} (ideal: 0.7-1.2)\n\
             - Keyword retention rate: {:.2}% (ideal: >25%)\n\
             - Content sampling similarity: {:.2}% (ideal: >10%)",
            self.score * 100.0,
            self.paragraph_ratio.min(1.5),
            self.length_ratio.min(1.5),
            self.keyword_retention * 100.0,
            self.sampled_similarity * 100.0
        )
    }
}

/// Count `\n\n` delimited blocks the same way `str.split("\n\n")` does.
fn count_paragraphs(text: &[u8]) -> u64 {
    let mut count = 1u64;
    let mut i = 0usize;
    while i + 1 < text.len() {
        if text[i] == b'\n' && text[i + 1] == b'\n' {
            count += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    count
}

fn non_whitespace_len(text: &[u8]) -> u64 {
    text.iter().filter(|&&b| !WS[b as usize]).count() as u64
}

#[inline]
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Maximal runs of ASCII upper case letters that are surrounded by word
/// boundaries: the byte level equivalent of `\b([A-Z]{2,})\b`.
fn collect_keywords<'a>(text: &'a [u8], out: &mut Vec<&'a [u8]>) {
    let mut i = 0usize;
    while i < text.len() {
        if text[i].is_ascii_uppercase() {
            let start = i;
            while i < text.len() && text[i].is_ascii_uppercase() {
                i += 1;
            }
            let run = &text[start..i];
            let before_ok = start == 0 || !is_word(text[start - 1]);
            let after_ok = i == text.len() || !is_word(text[i]);
            if run.len() >= 2 && before_ok && after_ok {
                out.push(run);
            }
        } else {
            i += 1;
        }
    }
}

/// Split into paragraphs without copying: returns byte ranges.
fn paragraph_ranges(text: &[u8]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i + 1 < text.len() {
        if text[i] == b'\n' && text[i + 1] == b'\n' {
            ranges.push((start, i));
            start = i + 2;
            i += 2;
        } else {
            i += 1;
        }
    }
    ranges.push((start, text.len()));
    ranges
}

/// Evenly spaced subset of `ranges` of at most `limit` entries.
fn even_sample(ranges: &[(usize, usize)], limit: usize) -> Vec<(usize, usize)> {
    if ranges.len() <= limit {
        return ranges.to_vec();
    }
    let step = ranges.len() / limit;
    (0..limit).map(|i| ranges[i * step]).collect()
}

fn word_slices<'a>(par: &'a [u8], out: &mut Vec<&'a [u8]>) {
    let mut i = 0usize;
    while i < par.len() {
        if is_word(par[i]) {
            let start = i;
            while i < par.len() && is_word(par[i]) {
                i += 1;
            }
            out.push(&par[start..i]);
        } else {
            i += 1;
        }
    }
}

fn jaccard(a: &[&[u8]], b: &[&[u8]]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut intersection = 0usize;
    for w in a {
        if b.binary_search(w).is_ok() {
            intersection += 1;
        }
    }
    let union = a.len() + b.len() - intersection;
    intersection as f64 / union.max(1) as f64
}

pub fn verify(original: &[u8], processed: &[u8], opts: &VerifyOptions) -> VerifyReport {
    let paragraphs_in = count_paragraphs(original);
    let paragraphs_out = count_paragraphs(processed);
    let paragraph_ratio = paragraphs_out as f64 / (paragraphs_in.max(1)) as f64;

    let orig_len = non_whitespace_len(original);
    let proc_len = non_whitespace_len(processed);
    let length_ratio = proc_len as f64 / (orig_len.max(1)) as f64;

    let mut orig_keywords: Vec<&[u8]> = Vec::new();
    let mut proc_keywords: Vec<&[u8]> = Vec::new();
    collect_keywords(original, &mut orig_keywords);
    collect_keywords(processed, &mut proc_keywords);
    orig_keywords.sort_unstable();
    proc_keywords.sort_unstable();
    orig_keywords.dedup();
    proc_keywords.dedup();

    let keyword_retention = if orig_keywords.is_empty() {
        1.0
    } else {
        let retained = orig_keywords
            .iter()
            .filter(|w| proc_keywords.binary_search(w).is_ok())
            .count();
        retained as f64 / orig_keywords.len() as f64
    };

    // --- sampling similarity ------------------------------------------------
    let proc_ranges = paragraph_ranges(processed);
    let indexed = even_sample(&proc_ranges, opts.index_paragraphs);
    let mut words: Vec<&[u8]> = Vec::new();
    let mut index_words: Vec<&[u8]> = Vec::new();
    let mut postings: HashMap<&[u8], Vec<u32>> = HashMap::with_capacity(4096);
    for (idx, &(s, e)) in indexed.iter().enumerate() {
        words.clear();
        word_slices(&processed[s..e], &mut words);
        words.sort_unstable();
        words.dedup();
        index_words.extend_from_slice(&words);
        for w in &words {
            let entry = postings.entry(w).or_default();
            if entry.len() < opts.max_postings {
                entry.push(idx as u32);
            }
        }
    }
    index_words.sort_unstable();

    let orig_ranges = paragraph_ranges(original);
    let probes = even_sample(&orig_ranges, opts.probes);
    let mut total = 0.0f64;
    let mut used = 0usize;
    for &(s, e) in &probes {
        let para = &original[s..e];
        if para.len() < 20 {
            continue;
        }
        let mut probe_words: Vec<&[u8]> = Vec::new();
        word_slices(para, &mut probe_words);
        if probe_words.is_empty() {
            continue;
        }
        probe_words.sort_unstable();
        probe_words.dedup();

        // Seed candidates with the rarest probe word, fall back to a linear scan.
        let mut candidates: Vec<u32> = Vec::new();
        let mut best_seed: Option<&Vec<u32>> = None;
        for w in &probe_words {
            if let Some(p) = postings.get(w) {
                match best_seed {
                    None => best_seed = Some(p),
                    Some(cur) if p.len() < cur.len() => best_seed = Some(p),
                    _ => {}
                }
            }
        }
        match best_seed {
            Some(p) => candidates.extend_from_slice(p),
            None => candidates.extend(0..indexed.len() as u32),
        }
        candidates.sort_unstable();
        candidates.dedup();

        let mut best = 0.0f64;
        for &cand in candidates.iter().take(64) {
            let &(cs, ce) = &indexed[cand as usize];
            let mut cand_words: Vec<&[u8]> = Vec::new();
            word_slices(&processed[cs..ce], &mut cand_words);
            cand_words.sort_unstable();
            cand_words.dedup();
            let score = jaccard(&probe_words, &cand_words);
            if score > best {
                best = score;
            }
        }
        total += best;
        used += 1;
    }
    let sampled_similarity = if used == 0 { 0.0 } else { total / used as f64 };

    let score = (0.35 * paragraph_ratio.min(1.5)
        + 0.25 * length_ratio.min(1.5)
        + 0.25 * keyword_retention
        + 0.15 * sampled_similarity)
        .min(1.0);

    // Structural signals decide pass/fail. The length ratio is only a hard
    // requirement when the converter did not claim to remove much: a manual
    // that is mostly option blocks keeps a small fraction of its bytes and
    // that is perfectly correct.
    let min_length_ratio = if opts.removed_ratio > 0.3 { 0.05 } else { 0.6 };

    VerifyReport {
        passed: paragraph_ratio >= 0.5
            && keyword_retention >= 0.25
            && length_ratio >= min_length_ratio,
        score,
        paragraph_ratio,
        length_ratio,
        keyword_retention,
        sampled_similarity,
        paragraphs_in,
        paragraphs_out,
    }
}
