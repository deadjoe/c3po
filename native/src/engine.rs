//! Core cleaning engine: byte scanners for every cleanup rule.

use memmap2::MmapOptions;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// lookup tables
// ---------------------------------------------------------------------------

/// ASCII whitespace, the byte level equivalent of Python's `\s` for ASCII.
/// `\x0b`/`\x0c` are included because Python's `\s` treats them as whitespace.
pub(crate) const WS: [bool; 256] = {
    let mut t = [false; 256];
    t[0x09] = true;
    t[0x0a] = true;
    t[0x0b] = true;
    t[0x0c] = true;
    t[0x0d] = true;
    t[0x20] = true;
    t
};

/// Characters dropped by the `control_chars` rule.
///
/// Mirrors `[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]`.
const CTRL: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = matches!(i, 0x00..=0x08 | 0x0b | 0x0c | 0x0e..=0x1f | 0x7f..=0x9f);
        i += 1;
    }
    t
};

/// UTF-8 continuation byte mask, used to copy multi byte sequences verbatim.
const fn utf8_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead & 0xe0 == 0xc0 {
        2
    } else if lead & 0xf0 == 0xe0 {
        3
    } else if lead & 0xf8 == 0xf0 {
        4
    } else {
        1 // invalid lead byte: keep it as an opaque byte
    }
}

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------

/// Which cleanup rules are active. Rules can be toggled individually because
/// some of them are intentionally lossy (see `README`/`PERFORMANCE.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// `^\s*\*{3}.*?\*{3}\s*$` - decorated banner lines.
    pub headers: bool,
    /// `^\s*[-=_]{3,}\s*$` - horizontal rules.
    pub separator: bool,
    /// Bracketed menu areas.
    pub menu: bool,
    /// `^\s*\[([^]]+)\].*?(?=\n\n|\Z)` - keep `[name]`, drop the rest of the block.
    pub menu_items: bool,
    /// Control characters.
    pub control_chars: bool,
    /// Collapse `\n{3,}` into `\n\n`.
    pub empty_lines: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            headers: true,
            separator: true,
            menu: true,
            menu_items: true,
            control_chars: true,
            empty_lines: true,
        }
    }
}

impl Rules {
    pub const NAMES: [&'static str; 6] = [
        "headers",
        "separator",
        "menu",
        "menu_items",
        "control_chars",
        "empty_lines",
    ];

    /// Parse a rule specification: `all`, `none`, or a comma separated list of
    /// rule names (prefix with `-` to disable a single rule).
    ///
    /// An explicit list means *exactly these rules*: anything not mentioned is
    /// off. That is what makes `--rules=headers,control_chars` mean something
    /// other than "everything".
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        match trimmed {
            "all" | "" => return Ok(Rules::default()),
            _ => {}
        }
        let mut rules = Rules {
            headers: false,
            separator: false,
            menu: false,
            menu_items: false,
            control_chars: false,
            empty_lines: false,
        };
        for part in trimmed.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (name, enable) = match part.strip_prefix('-') {
                Some(n) => (n, false),
                None => (part, true),
            };
            // `all` / `none` are also accepted inside a list so that
            // `--rules=none,headers` reads the way it looks.
            if matches!(name, "all" | "none") {
                let on = enable && name == "all";
                rules.headers = on;
                rules.separator = on;
                rules.menu = on;
                rules.menu_items = on;
                rules.control_chars = on;
                rules.empty_lines = on;
                continue;
            }
            let slot = match name {
                "headers" => &mut rules.headers,
                "separator" => &mut rules.separator,
                "menu" => &mut rules.menu,
                "menu_items" => &mut rules.menu_items,
                "control_chars" | "control" => &mut rules.control_chars,
                "empty_lines" | "empty" => &mut rules.empty_lines,
                other => return Err(format!("unknown rule '{other}'")),
            };
            *slot = enable;
        }
        Ok(rules)
    }

    #[inline]
    fn line_rules_active(&self) -> bool {
        self.headers || self.separator || self.menu
    }

    pub fn enabled(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        for (name, on) in [
            ("headers", self.headers),
            ("separator", self.separator),
            ("menu", self.menu),
            ("menu_items", self.menu_items),
            ("control_chars", self.control_chars),
            ("empty_lines", self.empty_lines),
        ] {
            if on {
                v.push(name);
            }
        }
        v
    }
}

// ---------------------------------------------------------------------------
// statistics
// ---------------------------------------------------------------------------

/// Per rule accounting of what was removed. Cheap: plain counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub paragraphs: u64,
    pub lines: u64,
    pub headers_removed: u64,
    pub separators_removed: u64,
    pub menu_removed: u64,
    pub menu_items_removed: u64,
    pub control_chars_removed: u64,
    pub blank_lines_collapsed: u64,
}

impl Stats {
    pub fn merge(&mut self, other: &Stats) {
        self.output_bytes += other.output_bytes;
        self.paragraphs += other.paragraphs;
        self.lines += other.lines;
        self.headers_removed += other.headers_removed;
        self.separators_removed += other.separators_removed;
        self.menu_removed += other.menu_removed;
        self.menu_items_removed += other.menu_items_removed;
        self.control_chars_removed += other.control_chars_removed;
        self.blank_lines_collapsed += other.blank_lines_collapsed;
    }

    pub fn removed_bytes(&self) -> u64 {
        self.input_bytes.saturating_sub(self.output_bytes)
    }
}

// ---------------------------------------------------------------------------
// engine
// ---------------------------------------------------------------------------

/// Reusable per worker scratch space so the hot loop never allocates.
#[derive(Default)]
struct Scratch {
    a: Vec<u8>,
    b: Vec<u8>,
}

#[derive(Default)]
pub struct Engine {
    pub rules: Rules,
    /// Number of parallel workers. `0` means "use the Rayon default".
    pub workers: usize,
    /// Emit an empty line where a header/separator line was removed.
    ///
    /// `false` (default) drops the line completely, which is what most users
    /// want. `true` reproduces the artefact of the original regex pipeline,
    /// where the pattern matched the line *text* but not its newline, so a
    /// removed banner left a blank line behind.
    pub keep_blank_lines: bool,
    /// Range size gate override. `None` means "read `C3PO_FORCE_RANGES`".
    ///
    /// Tests set this instead of mutating the process environment. See
    /// `range_gate` for why that matters.
    pub range_gate: Option<usize>,
}

impl Engine {
    pub fn new(rules: Rules, workers: usize) -> Self {
        Self {
            rules,
            workers,
            keep_blank_lines: false,
            range_gate: None,
        }
    }

    /// Force multi range splitting on small inputs, for tests only.
    #[cfg(test)]
    pub fn with_range_gate(mut self, gate: usize) -> Self {
        self.range_gate = Some(gate);
        self
    }

    /// Convert a file on disk. Uses `mmap` + Rayon and never materialises the
    /// whole input as a Python/Rust owned string. Peak memory is proportional
    /// to the *output* size, not the input size.
    pub fn convert_file(&self, input: &Path, output: &Path) -> std::io::Result<Stats> {
        let file = File::open(input)?;
        let len = file.metadata()?.len() as usize;
        // SAFETY: the mapping is read only and the file is not modified.
        let mmap = unsafe { MmapOptions::new().map(&file)? };

        let mut parts = self.process_ranges(&mmap);
        let mut stats = Stats::default();
        for (_, st) in parts.iter_mut() {
            st.input_bytes = 0;
            stats.merge(st);
        }
        if self.rules.empty_lines {
            stats.blank_lines_collapsed += self.fix_seams(&mut parts);
        }

        stats.input_bytes = len as u64;
        let written: usize = parts.iter().map(|(p, _)| p.len()).sum();
        stats.output_bytes = written as u64;

        // Write the parts straight out instead of concatenating them first:
        // that keeps peak memory at one output sized buffer and skips a full
        // extra pass over the data.
        let mut writer = BufWriter::with_capacity(1 << 20, File::create(output)?);
        for (part, _) in parts.iter() {
            writer.write_all(part)?;
        }
        writer.flush()?;
        Ok(stats)
    }

    /// Convert an in-memory buffer. Used by tests, the fuzz harness and by the
    /// Python bindings.
    pub fn convert_bytes(&self, input: &[u8]) -> (Vec<u8>, Stats) {
        let mut parts = self.process_ranges(input);
        let mut stats = Stats::default();
        for (_, st) in parts.iter_mut() {
            st.input_bytes = 0;
            stats.merge(st);
        }
        if self.rules.empty_lines {
            stats.blank_lines_collapsed += self.fix_seams(&mut parts);
        }

        let mut out: Vec<u8> = Vec::with_capacity(input.len());
        for (mut part, _) in parts.into_iter() {
            out.append(&mut part);
        }
        stats.input_bytes = input.len() as u64;
        stats.output_bytes = out.len() as u64;
        (out, stats)
    }

    /// Run every paragraph of `input` through the rules, in parallel.
    ///
    /// Ranges are independent: each one owns whole paragraphs, so the results
    /// can be concatenated in order without any cross range communication.
    fn process_ranges(&self, input: &[u8]) -> Vec<(Vec<u8>, Stats)> {
        let ranges = match self.range_gate {
            Some(gate) => plan_ranges_with_gate(input, self.workers, gate),
            None => plan_ranges(input, self.workers),
        };
        ranges
            .par_iter()
            .map(|&(start, end)| {
                let mut scratch = Scratch::default();
                let mut stats = Stats::default();
                let mut out = Vec::with_capacity(end - start);
                self.clean_range(&input[start..end], &mut scratch, &mut out, &mut stats);
                if self.rules.empty_lines {
                    stats.blank_lines_collapsed = collapse_blank_lines(&mut out);
                }
                (out, stats)
            })
            .collect()
    }

    /// Repair the paragraph seams between adjacent ranges.
    ///
    /// Every range collapses `\n{3,}` on its own, but a run of blank lines that
    /// straddles a seam is only visible once the ranges are put back together.
    ///
    /// The open run has to be *carried* from part to part. Capping each boundary
    /// independently is not enough, because a range that consists of nothing but
    /// newlines keeps the run open:
    ///
    /// ```text
    /// parts = ["\n", "\n", "\n", "text"]
    /// pairwise cap -> "\n" "\n" "\n" "text"   three newlines, wrong
    /// carried run  -> "\n" ""   "\n" "text"   two newlines, right
    /// ```
    ///
    /// That is what made the output depend on the worker count. A run is just a
    /// block of consecutive newlines, so it does not matter which part the
    /// dropped bytes are taken from: trimming the current part is enough and
    /// never has to reach back into an already processed one.
    fn fix_seams(&self, parts: &mut [(Vec<u8>, Stats)]) -> u64 {
        let mut removed = 0u64;
        // Length of the newline run that is still open at the current position.
        let mut pending = 0usize;

        for part in parts.iter_mut() {
            let buf = &mut part.0;
            if buf.is_empty() {
                continue;
            }
            let lead = leading_newlines(buf);
            // a part made only of newlines merges into the open run
            let all_newlines = lead == buf.len();
            // how many of this part's newlines still fit in a run of two
            let keep = 2usize.saturating_sub(pending);

            if all_newlines {
                let drop = buf.len() - keep.min(buf.len());
                if drop > 0 {
                    buf.truncate(keep);
                    removed += drop as u64;
                }
                pending += keep.min(buf.len());
            } else {
                if lead > keep {
                    buf.drain(..lead - keep);
                    removed += (lead - keep) as u64;
                }
                // the part has content, so the run closes here and a new one may
                // start at its tail
                pending = trailing_newlines(buf);
            }
        }

        removed
    }

    /// Process one paragraph aligned byte range.
    fn clean_range(&self, src: &[u8], scratch: &mut Scratch, out: &mut Vec<u8>, stats: &mut Stats) {
        let mut pos = 0usize;
        while pos < src.len() {
            let rel = match find_paragraph_end(&src[pos..]) {
                Some(r) => r,
                None => {
                    self.clean_paragraph(&src[pos..], scratch, out, stats);
                    break;
                }
            };
            self.clean_paragraph(&src[pos..pos + rel], scratch, out, stats);
            out.push(b'\n');
            out.push(b'\n');
            pos += rel + 2;
        }
    }

    /// Apply every enabled rule to a single paragraph.
    ///
    /// Rules run in the same order as the reference implementation
    /// (headers -> separator -> menu -> menu_items -> control_chars) but are
    /// confined to one paragraph, which is what makes the result deterministic.
    fn clean_paragraph(
        &self,
        para: &[u8],
        scratch: &mut Scratch,
        out: &mut Vec<u8>,
        stats: &mut Stats,
    ) {
        if para.is_empty() {
            stats.paragraphs += 1;
            return;
        }
        stats.paragraphs += 1;

        let mut current: &[u8] = para;

        if self.rules.line_rules_active() {
            scratch.a.clear();
            line_filter(
                para,
                &self.rules,
                self.keep_blank_lines,
                &mut scratch.a,
                stats,
            );
            current = &scratch.a;
        }

        if self.rules.menu_items {
            scratch.b.clear();
            menu_items(current, &mut scratch.b, stats);
            current = &scratch.b;
        }

        if self.rules.control_chars {
            filter_control(current, out, stats);
        } else {
            out.extend_from_slice(current);
        }
    }
}

// ---------------------------------------------------------------------------
// rules
// ---------------------------------------------------------------------------

#[inline]
fn trim_bounds(slice: &[u8]) -> (usize, usize) {
    let mut start = 0;
    let mut end = slice.len();
    while start < end && WS[slice[start] as usize] {
        start += 1;
    }
    while end > start && WS[slice[end - 1] as usize] {
        end -= 1;
    }
    (start, end)
}

/// `*** ... ***` banner line.
#[inline]
fn is_header(trimmed: &[u8]) -> bool {
    trimmed.len() >= 6
        && trimmed[0] == b'*'
        && trimmed[1] == b'*'
        && trimmed[2] == b'*'
        && memchr::memmem::find(&trimmed[3..], b"***").is_some()
}

/// `---`, `===`, `___` horizontal rule.
#[inline]
fn is_separator(trimmed: &[u8]) -> bool {
    trimmed.len() >= 3 && trimmed.iter().all(|&c| matches!(c, b'-' | b'=' | b'_'))
}

/// Bracketed menu area header: `[...menu...]` and nothing else on the line.
#[inline]
fn is_menu_line(trimmed: &[u8]) -> bool {
    trimmed.starts_with(b"[")
        && trimmed.ends_with(b"]")
        && trimmed.len() > 2
        && memchr::memmem::find(trimmed, b"menu").is_some()
}

/// Single pass over the lines of a paragraph, dropping header/separator lines
/// and stopping at a menu area (everything after it belongs to the menu).
fn line_filter(src: &[u8], rules: &Rules, keep_blank: bool, out: &mut Vec<u8>, stats: &mut Stats) {
    let mut pos = 0usize;
    while pos < src.len() {
        let line_end = match memchr::memchr(b'\n', &src[pos..]) {
            Some(p) => pos + p,
            None => src.len(),
        };
        let line = &src[pos..line_end];
        stats.lines += 1;

        let (ts, te) = trim_bounds(line);
        let trimmed = &line[ts..te];

        let mut drop = false;
        if rules.headers && is_header(trimmed) {
            drop = true;
            stats.headers_removed += 1;
        } else if rules.separator && is_separator(trimmed) {
            drop = true;
            stats.separators_removed += 1;
        }

        if !drop && rules.menu && is_menu_line(trimmed) {
            // Drop this line and everything that follows inside the paragraph.
            stats.menu_removed += 1;
            return;
        }

        if !drop {
            out.extend_from_slice(line);
        }
        if line_end < src.len() && (!drop || keep_blank) {
            out.push(b'\n');
        }
        if line_end == src.len() {
            return;
        }
        pos = line_end + 1;
    }
}

/// `^\s*\[([^]]+)\].*?(?=\n\n|\Z)` -> `\1`
///
/// If the paragraph starts with `[name]` the whole paragraph is replaced by
/// `name`; otherwise the paragraph is copied through untouched.
fn menu_items(para: &[u8], out: &mut Vec<u8>, stats: &mut Stats) {
    let (ts, te) = trim_bounds(para);
    if te > ts && para[ts] == b'[' {
        if let Some(rel) = memchr::memchr(b']', &para[ts + 1..]) {
            let inner_end = ts + 1 + rel;
            if inner_end > ts + 1 {
                out.extend_from_slice(&para[ts + 1..inner_end]);
                stats.menu_items_removed += 1;
                return;
            }
        }
    }
    out.extend_from_slice(para);
}

/// Drop control characters. Multi byte UTF-8 sequences are copied verbatim so
/// the output stays valid UTF-8 (the Python version decodes to `str` first and
/// therefore corrupts invalid input with U+FFFD).
fn filter_control(src: &[u8], out: &mut Vec<u8>, stats: &mut Stats) {
    let mut i = 0usize;
    while i < src.len() {
        let b = src[i];
        if b < 0x80 {
            if CTRL[b as usize] {
                stats.control_chars_removed += 1;
                i += 1;
                continue;
            }
            out.push(b);
            i += 1;
        } else {
            let mut len = utf8_len(b);
            if i + len > src.len() {
                len = src.len() - i;
            }
            // A C1 control character (U+0080..U+009F) is `C2 80..9F`; the
            // reference implementation removes it because it operates on
            // decoded characters.
            if b == 0xc2 && len == 2 && (0x80..=0x9f).contains(&src[i + 1]) {
                stats.control_chars_removed += 1;
                i += 2;
                continue;
            }
            out.extend_from_slice(&src[i..i + len]);
            i += len;
        }
    }
}

/// Number of newlines at the very end of `buf`.
#[inline]
fn trailing_newlines(buf: &[u8]) -> usize {
    let mut n = 0;
    for &b in buf.iter().rev() {
        if b != b'\n' {
            break;
        }
        n += 1;
    }
    n
}

/// Number of newlines at the very start of `buf`.
#[inline]
fn leading_newlines(buf: &[u8]) -> usize {
    let mut n = 0;
    for &b in buf {
        if b != b'\n' {
            break;
        }
        n += 1;
    }
    n
}

/// Cheap pre-check: does the buffer contain a run of three or more newlines?
///
/// Real documents almost never contain one, so the compaction pass below is
/// skipped entirely and the rule costs a single `memchr` sweep.
fn has_long_newline_run(buf: &[u8]) -> bool {
    let mut i = 0usize;
    while let Some(off) = memchr::memchr(b'\n', &buf[i..]) {
        i += off;
        if buf.get(i + 1) == Some(&b'\n') && buf.get(i + 2) == Some(&b'\n') {
            return true;
        }
        i += 1;
    }
    false
}

/// Collapse every run of three or more newlines into exactly two.
/// Returns the number of bytes removed. In place, single pass.
fn collapse_blank_lines(buf: &mut Vec<u8>) -> u64 {
    if !has_long_newline_run(buf) {
        return 0;
    }
    let mut removed = 0u64;
    let mut read = 0usize;
    let mut write = 0usize;
    while read < buf.len() {
        let end = match memchr::memchr(b'\n', &buf[read..]) {
            Some(off) => read + off,
            None => buf.len(),
        };
        let n = end - read;
        buf.copy_within(read..end, write);
        write += n;
        read = end;
        if read >= buf.len() {
            break;
        }
        let start = read;
        read += 1;
        while read < buf.len() && buf[read] == b'\n' {
            read += 1;
        }
        let run = read - start;
        let keep = if run >= 3 { 2 } else { run };
        removed += (run - keep) as u64;
        for _ in 0..keep {
            buf[write] = b'\n';
            write += 1;
        }
    }
    buf.truncate(write);
    removed
}

// ---------------------------------------------------------------------------
// parallel range planning
// ---------------------------------------------------------------------------

/// Find the end of the current paragraph, i.e. the offset of the first `\n` of
/// the first `\n\n` pair. `None` when the remainder has no blank line.
#[inline]
fn find_paragraph_end(hay: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while let Some(p) = memchr::memchr(b'\n', &hay[i..]) {
        let at = i + p;
        if at + 1 < hay.len() && hay[at + 1] == b'\n' {
            return Some(at);
        }
        i = at + 1;
    }
    None
}

/// Split `data` into paragraph aligned ranges. Ranges always start immediately
/// after a `\n\n`, so no paragraph is ever shared between two workers and the
/// concatenated result is identical to a single threaded run.
pub fn plan_ranges(data: &[u8], workers: usize) -> Vec<(usize, usize)> {
    plan_ranges_with_gate(data, workers, range_gate())
}

/// The size gate below which a document is never split into ranges.
///
/// `C3PO_FORCE_RANGES` lowers it. It exists so the differential fuzzer can
/// exercise multi range seams on tiny inputs instead of having to generate
/// 64 KiB documents for every case.
///
/// This reads a process wide environment variable, which is why the tests do
/// not go through it: `std::env::set_var` is `unsafe` because it is not
/// thread safe, and `cargo test` runs tests in parallel threads. A test that
/// set the variable would race with `ranges_are_paragraph_aligned` and
/// `range_boundaries_are_decomposition_starts` reading it at the same time, and
/// with its own `remove_var`. Tests use `Engine::with_range_gate` instead, so
/// the only `unsafe` left in the crate is the read only `mmap`.
pub fn range_gate() -> usize {
    std::env::var("C3PO_FORCE_RANGES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 16)
}

/// `plan_ranges` with an explicit gate, for callers that must not touch the
/// process environment.
///
/// Args:
///     data: the document
///     workers: requested parallelism, clamped to 1..=256
///     gate: documents smaller than this are returned as a single range
///
/// Returns:
///     Vec<(usize, usize)>: contiguous, paragraph aligned ranges
pub fn plan_ranges_with_gate(data: &[u8], workers: usize, gate: usize) -> Vec<(usize, usize)> {
    let len = data.len();
    if len == 0 {
        return vec![(0, 0)];
    }
    let workers = workers.clamp(1, 256);
    let targets = (workers * 4).max(1);
    if len < gate || targets <= 1 {
        return vec![(0, len)];
    }

    let mut ranges = Vec::with_capacity(targets + 1);
    let step = len / targets;
    let mut pos = 0usize;
    for t in 1..targets {
        if let Some(p) = paragraph_start_at(data, step * t, pos) {
            ranges.push((pos, p));
            pos = p;
        }
    }
    ranges.push((pos, len));
    ranges
}

/// First paragraph start at or after `want` that is past `pos`.
///
/// "Paragraph start" has to mean *the* start the `\n\n` decomposition actually
/// produces, not just "after any `\n\n`". Inside a run of three or more newlines
/// the first `\n\n` is not the pair the decomposition consumes, so snapping
/// there moves a leading `\n` into the previous range and changes the output.
///
/// For a newline run that starts at `s` the decomposition always consumes
/// `[s, s+2)` first, which makes `s + 2` a paragraph start. So the search finds
/// the next `\n\n` and then walks back to the start of its run.
fn paragraph_start_at(data: &[u8], want: usize, pos: usize) -> Option<usize> {
    let len = data.len();
    let mut i = want.min(len);
    while i < len {
        let j = i + find_paragraph_end(&data[i..])?;
        let mut s = j;
        while s > 0 && data[s - 1] == b'\n' {
            s -= 1;
        }
        let p = s + 2;
        if p > pos && p < len {
            return Some(p);
        }
        // this run belongs to the previous range, look at the next one
        i = j + 2;
    }
    None
}

/// Worker count helper shared with the CLI.
pub fn detect_workers() -> usize {
    static CACHED: AtomicUsize = AtomicUsize::new(0);
    let cached = CACHED.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    CACHED.store(n, Ordering::Relaxed);
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_blank_lines() {
        let mut buf = b"a\n\n\n\nb".to_vec();
        let removed = collapse_blank_lines(&mut buf);
        assert_eq!(removed, 2);
        assert_eq!(buf, b"a\n\nb");
    }

    #[test]
    fn ranges_are_paragraph_aligned() {
        let data = "a\n\nb\n\nc\n\nd".repeat(100).into_bytes();
        let ranges = plan_ranges(&data, 4);
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges.last().unwrap().1, data.len());
        // ranges are contiguous and cover everything exactly once
        for w in ranges.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        for (s, _) in &ranges {
            // every range must start right after "\n\n" (or at 0)
            assert!(
                *s == 0 || &data[*s - 2..*s] == b"\n\n",
                "unaligned start {s}"
            );
        }
    }

    /// Every boundary must be a start the `\n\n` decomposition really produces.
    ///
    /// `\n\n\n` is *not* two paragraphs: a non overlapping split consumes the
    /// first pair and leaves the third newline to the next paragraph. A planner
    /// that snaps to "the first `\n\n` at or after the target" lands one byte
    /// too late inside such a run and moves that leading newline into the
    /// previous range, which changes the output depending on the worker count.
    #[test]
    fn range_boundaries_are_decomposition_starts() {
        // pseudo random document: irregular paragraph sizes and newline runs of
        // every length, so range boundaries land at all kinds of offsets. The
        // bracket blocks matter because the `menu_items` rule strips a
        // `[block]` paragraph, which amplifies a misplaced leading newline.
        let mut seed = 0x2545_F491_u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize
        };
        let mut data: Vec<u8> = Vec::new();
        while data.len() < 400_000 {
            data.extend_from_slice(b"head");
            data.extend(std::iter::repeat_n(b'\n', 1 + rand() % 10));
            match rand() % 3 {
                0 => data.extend_from_slice(b"[ mysqld ]\n body\n"),
                1 => data.extend_from_slice(b"plain prose line\n"),
                _ => data.extend_from_slice(b"----------\n\tTABBED \n"),
            }
            data.extend(std::iter::repeat_n(b'\n', 1 + rand() % 8));
        }

        // the set of offsets the decomposition itself produces; only offset 0
        // is a start to begin with
        let mut starts = vec![false; data.len() + 1];
        starts[0] = true;
        let mut pos = 0usize;
        while pos < data.len() {
            match find_paragraph_end(&data[pos..]) {
                Some(rel) => {
                    let next = pos + rel + 2;
                    if next <= data.len() {
                        starts[next] = true;
                    }
                    pos = next;
                }
                None => break,
            }
        }

        for workers in [1usize, 2, 3, 5, 7, 11, 16, 64] {
            for (s, e) in plan_ranges(&data, workers) {
                assert!(
                    s == 0 || starts[s],
                    "worker {workers}: start {s} is not a paragraph start"
                );
                assert!(
                    e == 0 || e == data.len() || starts[e],
                    "worker {workers}: end {e} is not a paragraph start"
                );
            }
        }
    }

    #[test]
    fn parallel_matches_serial() {
        let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../mysql-9.2.info"))
            .unwrap_or_else(|_| b"a\n\nb\n\n".to_vec());
        let serial = Engine::new(Rules::default(), 1).convert_bytes(&data).0;
        let parallel = Engine::new(Rules::default(), 8).convert_bytes(&data).0;
        assert_eq!(serial, parallel);
    }

    /// A run of blank lines that spans three ranges must still collapse to two.
    ///
    /// Regression test: the seam repair used to cap every boundary on its own,
    /// which left `["\n", "\n", "\n"]` intact because each pair only added up to
    /// two. The output then depended on the worker count.
    #[test]
    fn blank_line_run_spanning_three_ranges_collapses() {
        // force a split so the ranges are tiny and land inside the newline run.
        // Set on the engine, not on the process: `std::env::set_var` is `unsafe`
        // and `cargo test` runs tests in parallel, so a global write here would
        // race with the other `plan_ranges` tests reading it.
        let engine = Engine::new(Rules::default(), 5).with_range_gate(1);
        let data = b"-------------- \n\n]\n\n\n\n\n";
        let (out, _) = engine.convert_bytes(data);
        assert_eq!(out, b"\n\n]\n\n".to_vec());

        let parts: Vec<Vec<u8>> = vec![
            b"\n".to_vec(),
            b"\n".to_vec(),
            b"\n".to_vec(),
            b"text".to_vec(),
        ];
        let mut parts: Vec<(Vec<u8>, Stats)> =
            parts.into_iter().map(|p| (p, Stats::default())).collect();
        engine.fix_seams(&mut parts);
        let joined: Vec<u8> = parts.into_iter().flat_map(|(p, _)| p).collect();
        assert_eq!(joined, b"\n\ntext".to_vec());
    }

    /// The gate must be an engine property, not a process global.
    ///
    /// Regression test for the `unsafe { std::env::set_var(...) }` that used to
    /// live in `blank_line_run_spanning_three_ranges_collapses`. Two tests in
    /// this module call `plan_ranges` while that one mutated the environment,
    /// which is a data race the compiler only warns about via `unsafe`.
    #[test]
    fn the_range_gate_is_per_engine_not_per_process() {
        let data = b"a\n\nb\n\nc\n\nd".to_vec();
        let split = Engine::new(Rules::default(), 4).with_range_gate(1);
        let single = Engine::new(Rules::default(), 4);
        // The gated engine must actually split; the default one must not.
        let (gated, _) = split.convert_bytes(&data);
        let (plain, _) = single.convert_bytes(&data);
        assert_eq!(gated, plain);
        // and the gate really changed the plan, not just the output
        assert!(plan_ranges_with_gate(&data, 4, 1).len() > 1);
        assert_eq!(plan_ranges_with_gate(&data, 4, usize::MAX).len(), 1);
    }
}
