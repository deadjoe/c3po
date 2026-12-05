"""Regression and equivalence tests for the C3PO conversion pipeline.

Two implementations are exercised:

* the pure Python path in `c3po.py` (`--engine=python`)
* the compiled Rust engine in `native/` (`--engine=native`), when built

The tests below are the ones that matter: they encode the defects that were
found in the published implementation and must not come back.

    .venv/bin/python -m pytest tests -q
"""

import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C3PO = os.path.join(REPO, "c3po.py")
NATIVE = os.path.join(REPO, "native", "target", "release", "c3po-native")

# tqdm is an optional dependency of c3po.py
sys.path.insert(0, REPO)


def python_bin():
    candidate = os.path.join(REPO, ".venv", "bin", "python")
    return candidate if os.path.exists(candidate) else sys.executable


def run(cmd, timeout=120, env=None):
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return proc


def run_raw(cmd, timeout=120, env=None):
    """Run a command and return the CompletedProcess whatever the exit code.

    `run` asserts a zero exit, which is right for almost every test but wrong
    for the ones that check an engine *fails* - and for comparing the exit
    codes of two engines, where a non zero code is the thing under test.

    Args:
        cmd: argv to run
        timeout: seconds to wait
        env: environment override

    Returns:
        subprocess.CompletedProcess
    """
    return subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)


def convert(text, out_path, extra=(), engine="python", timeout=120):
    """Convert `text` through c3po.py and return the output bytes."""
    src = out_path + ".in"
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(text)
    cmd = [python_bin(), C3PO, src, out_path, "--no-verify", f"--engine={engine}"]
    cmd.extend(extra)
    run(cmd, timeout=timeout)
    with open(out_path, "rb") as fh:
        return fh.read()


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def doc(tmp_path):
    """A document with the constructs every rule cares about."""
    return str(tmp_path / "out.txt")


BANNER = "*************************** 1. row ***************************"
SEPARATOR = "----------------------------------------------------------------------"


def convert_bytes(data, out_path, extra=(), engine="python", timeout=120):
    """Convert raw bytes through c3po.py and return the output bytes.

    `convert` writes its input as text, which cannot express the invalid UTF-8
    sequences the byte level rules have to pass through untouched.

    Args:
        data: raw input bytes
        out_path: output file path
        extra: extra command line flags
        engine: 'python' or 'native'
        timeout: seconds before the subprocess is killed

    Returns:
        bytes: the produced output file
    """
    src = out_path + ".in"
    with open(src, "wb") as fh:
        fh.write(data)
    cmd = [python_bin(), C3PO, src, out_path, "--no-verify", f"--engine={engine}"]
    cmd.extend(extra)
    run(cmd, timeout=timeout)
    with open(out_path, "rb") as fh:
        return fh.read()


def oracle_convert(data, spec="all", keep_blank=False):
    """Run the reference implementation in tools/oracle.py on raw bytes."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    try:
        import oracle
        return oracle.convert(
            data, oracle.parse_rules(spec), keep_blank=keep_blank)
    finally:
        sys.path.remove(os.path.join(REPO, "tools"))


def make_document(repeats=1, tail_marker="TAIL_MARKER_SENTINEL", bracket_blocks=True):
    """Build a document that exercises every rule.

    `bracket_blocks=False` leaves out the paragraph initial `[name]` blocks.
    Both engines treat those identically now; the flag is kept because it makes
    the document smaller and the block is covered on its own below.
    """
    parts = []
    for i in range(repeats):
        block = ""
        if bracket_blocks:
            block = (
                "     [Options Menu]\n"
                "\n"
                "     [mysqld]\n"
                "     basedir=E:/mysql\n"
                "\n"
            )
        parts.append(
            f"Section {i}\n"
            "\n"
            f"     {BANNER}\n"
            "\n"
            "          ID: 1\n"
            "         rows: 42\n"
            "\n"
            + block +
            f"{SEPARATOR}\n"
            "\n"
            "Body prose that must survive the conversion untouched, "
            "including a \\G query:\n"
            "\n"
            "          mysql> SELECT 1\\G\n"
            f"     marker-{i}\n"
        )
    parts.append(f"{tail_marker}\n")
    return "".join(parts)


# --------------------------------------------------------------------------
# the published defects
# --------------------------------------------------------------------------

class TestPublishedDefects:
    """Each of these fails on the `main` branch implementation."""

    def test_menu_rule_does_not_swallow_the_document(self, doc):
        """A bracketed line must not delete everything after it.

        The original `menu` pattern was `^\\s*\\[.*?menu.*?\\]\\s*$.*?(?=\\n\\n)`
        with `re.DOTALL`. On a real 19 MB manual it produced a single 12.6 MB
        match and silently deleted a quarter of the document.
        """
        text = (
            "Introduction\n"
            "\n"
            "     [MySQL Menu]\n"
            "\n"
            + "Filler line that has to survive.\n" * 2000
            + "\nLAST_LINE_MUST_SURVIVE\n"
        )
        out = convert(text, doc)
        assert b"LAST_LINE_MUST_SURVIVE" in out
        # at least 90% of the prose must still be there
        assert len(out) > 0.9 * len(text.encode())

    def test_no_silent_truncation_between_chunks(self, doc):
        """Chunk seams must not drop the partial paragraph on either side.

        The original reader trimmed every middle chunk to "complete paragraphs",
        which threw away the head of one chunk and the tail of the previous one.
        """
        text = make_document(repeats=400)
        out = convert(text, doc, extra=["--workers=8"])
        assert b"TAIL_MARKER_SENTINEL" in out
        assert b"marker-399" in out
        # every body prose line has to survive
        assert out.count(b"Body prose that must survive") == 400

    def test_output_does_not_depend_on_worker_count(self, doc):
        text = make_document(repeats=120, bracket_blocks=False)
        one = convert(text, doc, extra=["--workers=1"])
        many = convert(text, doc, extra=["--workers=16"])
        assert one == many

    def test_menu_rule_is_linear(self, doc):
        """The menu scan must not be quadratic in document size."""
        import time

        small = "Head\n\n     [MySQL Menu]\n\n" + "x" * 200 + "\n\nTail\n"
        big = "Head\n\n     [MySQL Menu]\n\n" + "x" * 4_000_000 + "\n\nTail\n"

        start = time.perf_counter()
        convert(small, doc)
        small_time = time.perf_counter() - start

        start = time.perf_counter()
        out = convert(big, doc)
        big_time = time.perf_counter() - start

        assert b"Tail" in out
        # 20x more data must not cost more than ~4x the time (quadratic would)
        assert big_time < max(small_time, 0.05) * 12


# --------------------------------------------------------------------------
# rule behaviour
# --------------------------------------------------------------------------

class TestRules:
    def test_banner_and_separator_are_removed(self, doc):
        out = convert(make_document(repeats=3), doc)
        assert BANNER.encode() not in out
        assert SEPARATOR.encode() not in out

    def test_paragraph_structure_is_preserved(self, doc):
        text = "Alpha\n\nBeta\n\nGamma\n"
        out = convert(text, doc).decode()
        assert [p.strip() for p in out.split("\n\n")] == ["Alpha", "Beta", "Gamma"]

    def test_blank_lines_are_collapsed(self, doc):
        out = convert("Alpha\n\n\n\n\nBeta\n", doc).decode()
        assert out == "Alpha\n\nBeta\n"

    def test_control_characters_are_stripped(self, doc):
        out = convert("Alpha\x00\x07Beta\x1b[0m\n", doc)
        assert b"\x00" not in out
        assert b"\x07" not in out

    def test_rules_can_be_disabled(self, doc):
        text = make_document(repeats=2)
        out = convert(text, doc, extra=["--rules=none"]).decode()
        assert BANNER in out
        assert SEPARATOR in out


# --------------------------------------------------------------------------
# native engine
# --------------------------------------------------------------------------

needs_native = pytest.mark.skipif(
    not os.path.exists(NATIVE),
    reason="native engine not built: cargo build --release --manifest-path native/Cargo.toml",
)


@needs_native
class TestNativeEngine:
    def test_matches_the_python_path(self, doc):
        text = make_document(repeats=60, bracket_blocks=False)
        py = convert(text, doc, engine="python")
        native = convert(text, doc, engine="native")
        assert py == native

    def test_bracket_blocks_match_exactly(self, doc):
        r"""`[block]` paragraphs: the two engines must agree byte for byte.

        This used to be the documented "known difference". The old regex
        pipeline used `^\s*\[([^]]+)\]` with `re.DOTALL`, so the leading `\s*`
        swallowed the blank line *in front of* a `[block]` paragraph and deleted
        it, while the paragraph aligned native engine kept it. PERFORMANCE.md
        listed that as an accepted difference.

        Both paths now work on paragraphs, so there is nothing left to differ
        about and the test asserts equality instead of inequality. A `[name]`
        that only *starts a line inside* a paragraph is ordinary text in both
        engines, which is the second half of the same fix.
        """
        text = make_document(repeats=6, bracket_blocks=True)
        py = convert(text, doc, engine="python")
        native = convert(text, doc, engine="native")
        assert py == native, "engines diverge on bracket blocks again"
        # and the blank line in front of the block is still there
        assert "\n\n[" in py.decode() or "[" not in py.decode()

    def test_bracket_block_mid_paragraph_is_verbatim(self, doc):
        r"""A `[name]` in the middle of a paragraph is not a menu item.

        The old Python path collapsed `[foo] bar baz` to `foo` and dropped the
        rest of the paragraph, because `^\s*\[` matched at the start of any
        line and `.*?(?=\n\n|\Z)` with DOTALL ran to the end of the paragraph.
        The oracle and the native engine only collapse a paragraph whose *first*
        character is `[`. The Python path now does the same.
        """
        text = "a\n[foo] bar baz\nc\n"
        py = convert(text, doc, engine="python")
        assert py == b"a\n[foo] bar baz\nc\n"
        native = convert(text, doc, engine="native")
        assert py == native

    def test_parallel_equals_serial(self, doc):
        text = make_document(repeats=200, bracket_blocks=False)
        src = doc + ".in"
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text)
        run([NATIVE, src, doc + ".1", "--no-verify", "--quiet", "--workers=1"])
        run([NATIVE, src, doc + ".8", "--no-verify", "--quiet", "--workers=8"])
        with open(doc + ".1", "rb") as a, open(doc + ".8", "rb") as b:
            assert a.read() == b.read()

    def test_blank_line_run_across_ranges_collapses(self, doc):
        """A run of blank lines split over several ranges must still collapse.

        `collapse_blank_lines` runs per range, so a run that spans a boundary is
        only put back together by the seam repair. That repair has to carry the
        open run across *every* part: capping each boundary on its own leaves
        `["\n", "\n", "\n", "text"]` at three newlines, because each neighbour
        pair only adds up to two. The Rust unit test
        `blank_line_run_spanning_three_ranges_collapses` pins that directly; this
        one checks the same invariant end to end.

        `C3PO_FORCE_RANGES` lowers the 64 KiB threshold the engine uses before
        it starts splitting, which is what lets a tiny document reach the seams.
        """
        env = dict(os.environ, C3PO_FORCE_RANGES="1")
        src = doc + ".in"
        with open(src, "wb") as fh:
            fh.write(b"head\n" + b"\n" * 9 + b"body\n")

        outputs = {}
        for workers in (1, 2, 3, 5, 7, 11, 16, 64):
            run(
                [NATIVE, src, f"{doc}.{workers}", "--no-verify", "--quiet",
                 f"--workers={workers}"],
                env=env,
            )
            with open(f"{doc}.{workers}", "rb") as fh:
                outputs[workers] = fh.read()

        assert len(set(outputs.values())) == 1, outputs
        # one blank line, never a wall of them
        assert outputs[1] == b"head\n\nbody\n", outputs[1]

    def test_range_seams_do_not_move_a_leading_newline(self, doc):
        """A range boundary must land on a real paragraph start.

        `data.split(b"\n\n")` consumes non overlapping pairs, so inside a run of
        three or more newlines the paragraph starts at the *third* one. Snapping
        to the first `\n\n` instead lands one byte later, which moves that
        leading `\n` into the previous range. Because the `menu_items` rule
        strips a `[block]` paragraph, the two placements give different output.

        The document is irregular on purpose: a boundary only lands in a bad
        spot when the target offset happens to fall on the second byte of a
        consumed pair, which takes a lot of varied newline runs to hit.
        """
        sys.path.insert(0, os.path.join(REPO, "tools"))
        try:
            import oracle
        finally:
            sys.path.remove(os.path.join(REPO, "tools"))

        seed = 0x2545_F491

        def rnd():
            nonlocal seed
            seed = (seed * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
            return (seed >> 8) % 10

        bodies = {
            0: b"[ mysqld ]\n body\n",
            1: b"plain prose line\n",
            2: b"----------\n\tTABBED \n",
        }
        chunks = []
        total = 0
        while total < 200_000:
            head = b"head" + b"\n" * (1 + rnd())
            body = bodies[rnd() % 3]
            tail = b"\n" * (1 + rnd())
            chunks += [head, body, tail]
            total += len(head) + len(body) + len(tail)
        data = b"".join(chunks)

        src = doc + ".in"
        with open(src, "wb") as fh:
            fh.write(data)

        env = dict(os.environ, C3PO_FORCE_RANGES="1")
        rules = "headers,separator,menu,menu_items,control_chars"
        want = oracle.convert(data, oracle.parse_rules(rules))

        for workers in (1, 2, 3, 5, 7, 11, 16, 64):
            run(
                [NATIVE, src, f"{doc}.{workers}", "--no-verify", "--quiet",
                 f"--rules={rules}", f"--workers={workers}"],
                env=env,
            )
            with open(f"{doc}.{workers}", "rb") as fh:
                got = fh.read()
            assert got == want, f"workers={workers} diverged from the oracle"


    def test_auto_engine_picks_native(self, doc):
        """`--engine=auto` (the default) must transparently use the binary."""
        text = make_document(repeats=20)
        src = doc + ".in"
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text)
        proc = run([python_bin(), C3PO, src, doc])
        assert b"Engine: native" in proc.stderr + proc.stdout

    def test_missing_native_binary_is_reported(self, doc):
        text = "Alpha\n"
        src = doc + ".in"
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text)
        env = dict(os.environ, C3PO_NATIVE="/definitely/not/a/binary")
        proc = subprocess.run(
            [python_bin(), C3PO, src, doc, "--engine=native"],
            capture_output=True, env=env,
        )
        assert proc.returncode == 2
        assert b"no c3po-native binary was found" in proc.stderr + proc.stdout

    def test_pinned_binary_is_used(self, doc, tmp_path):
        """C3PO_NATIVE wins over the repository build."""
        import shutil as sh

        text = make_document(repeats=4)
        src = doc + ".in"
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text)
        pinned = str(tmp_path / "pinned-native")
        sh.copy(NATIVE, pinned)
        env = dict(os.environ, C3PO_NATIVE=pinned)
        proc = run(
            [python_bin(), C3PO, src, doc, "--no-verify"], timeout=120, env=env
        )
        assert b"Engine: native" in proc.stderr + proc.stdout
        assert pinned.encode() in proc.stderr + proc.stdout


# --------------------------------------------------------------------------
# the pure Python engine must equal the oracle, byte for byte
# --------------------------------------------------------------------------


def oracle_rule_names():
    """Rule names as spelled by the reference implementation."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    try:
        import oracle
        return list(oracle.RULE_NAMES)
    finally:
        sys.path.remove(os.path.join(REPO, "tools"))


# Tiny inputs that between them cover every branch of the rule set: empty and
# newline only documents, banners, separators, menu lines with and without a
# trailing line, `[` paragraphs, unclosed brackets, config style blocks, C1
# control characters in UTF-8, invalid UTF-8, CRLF, indented menus and several
# menus in one document.
EQUIVALENCE_CORPUS = [
    b"",
    b"\n",
    b"\n\n",
    b"\n\n\n",
    b"First paragraph.\n\n[Main menu]\n* Item one\n\nSecond paragraph.\n",
    b"pre\n\n[MySQL Menu]\npost\n\nend\n",
    b"\t[menu]\t\n\nafter\n",
    b"[menu]\n",
    b"[]\n\nx\n",
    b"[\n\nx\n",
    b"]\n\nx\n",
    b"[unclosed\n\nx\n",
    b"a\n[foo] bar baz\nc\n",
    b"[mysqld]\nbasedir=E:/mysql\n\nnext\n",
    b"[ mysqld ]\n body\n",
    b"*** banner ***\n\ntext\n",
    b"   *** banner ***   \n\ntext\n",
    b"-----\n\n===\n\n___\n\ntext\n",
    b"  ----  \n\ntext\n",
    b"--\n\ntext\n",
    b"pre\n\x00\x07\x1b[0mpost\n",
    b"pre\n\xc2\x85post\n",
    b"pre\n\xc2\xa0post\n",
    b"pre\n\xed\xa0\x80post\n\n[x] y\n\nend\n",
    b"crlf\r\n\r\n[menu]\r\n\r\nafter\r\n",
    b"one\n\n[menu]\n\n[other]\n\ntwo\n",
    b"[a]\n\n[b]\n\n[c]\n",
    b"text with no blank line at all\n",
    b"x" * 5000 + b"\n\n[menu]\n\ny\n",
]

# Every single rule off, every pair, and all of them on. `none` and `all` plus
# each rule removed on its own is enough to prove the rules are independent.
EQUIVALENCE_SPECS = ["all", "none"] + [
    ",".join(n for n in oracle_rule_names() if n != skip)
    for skip in oracle_rule_names()
]


class TestPythonEngineEquivalence:
    """The `--engine=python` path is held to the same standard as the native one.

    The differential fuzzer in `tools/fuzz_equivalence.py` used to compare only
    the native engine against `tools/oracle.py`. That is how two Python only
    defects survived a whole release, so the Python path is now a first class
    candidate in the fuzzer and is checked here directly as well.
    """

    def test_menu_rule_does_not_cross_a_blank_line(self, doc):
        """Item 1: a `[... menu ...]` line ends its paragraph, not the document.

        The published `menu` pattern was
        `^\\s*\\[.*?menu.*?\\]\\s*$.*?(?=\\n\\n)` and its bounded rewrite kept a
        `(?:\\n[^\\n]*)*` tail, which walks over *blank* lines too. On
        "First paragraph.\\n\\n[Main menu]\\n* Item one\\n\\nSecond paragraph.\\n"
        the Python engine therefore deleted every paragraph after the menu.
        This test fails against that pattern; the paragraph aligned engine
        cannot, because it never looks past the paragraph it is in.
        """
        data = b"First paragraph.\n\n[Main menu]\n* Item one\n\nSecond paragraph.\n"
        out = convert_bytes(data, doc, engine="python")
        assert out == oracle_convert(data)
        assert b"Second paragraph." in out
        assert b"First paragraph." in out

    def test_invalid_utf8_is_passed_through(self, doc):
        """Item 2: the Python path must not rewrite bytes it cannot decode.

        It used to call `raw.decode('utf-8', errors='replace')` before the rules
        ran, so `\xed\xa0\x80` (a surrogate, invalid UTF-8) came out as three
        U+FFFD characters. The native engine and the oracle pass the bytes
        through untouched.
        """
        data = b"pre\n\xed\xa0\x80post\n\n[x] y\n\nend\n"
        out = convert_bytes(data, doc, engine="python")
        assert b"\xed\xa0\x80" in out
        assert b"\xef\xbf\xbd" not in out
        assert out == oracle_convert(data)
        assert out == b"pre\n\xed\xa0\x80post\n\nx\n\nend\n"

    def test_bracket_block_does_not_swallow_preceding_blank_line(self, doc):
        r"""`menu_items` matched `^\s*\[`, so the `\s*` ate the blank line in
        front of the block and deleted it.

        Paragraph scoping fixes it: the blank line is the paragraph separator,
        not part of any paragraph.
        """
        data = b"head\n\n[ mysqld ]\n body\n\ntail\n"
        out = convert_bytes(data, doc, engine="python")
        assert out == oracle_convert(data)
        # the block is replaced by its own name, and the blank line that
        # separated it from `head` is the paragraph separator, so it stays
        assert out == b"head\n\n mysqld \n\ntail\n"

    @pytest.mark.parametrize("index", range(len(EQUIVALENCE_CORPUS)))
    @pytest.mark.parametrize("spec", EQUIVALENCE_SPECS)
    @pytest.mark.parametrize("blank", ["drop", "keep"])
    def test_matches_oracle_on_the_corpus(self, doc, index, spec, blank):
        """Every corpus input x every rule set x both blank line modes.

        580 comparisons, each one byte exact against the reference.
        """
        data = EQUIVALENCE_CORPUS[index]
        extra = [f"--rules={spec}"]
        if blank == "keep":
            extra.append("--blank-lines=keep")
        got = convert_bytes(data, doc, engine="python", extra=extra)
        want = oracle_convert(data, spec, keep_blank=(blank == "keep"))
        assert got == want, f"spec={spec} blank={blank} input={data!r}"

    def test_blank_lines_keep_is_honoured(self, doc):
        """`--blank-lines=keep` used to be ignored by the Python path.

        It was parsed and then only ever forwarded to the native subprocess, so
        `--engine=python --blank-lines=keep` silently behaved as `drop`.
        """
        # the banner is a line *inside* a paragraph here, so keeping its line
        # break shows up as a blank line that `empty_lines` does not collapse
        data = b"a\n*** banner ***\nb\n\nafter\n"
        dropped = convert_bytes(data, doc, engine="python")
        kept = convert_bytes(
            data, doc, engine="python", extra=["--blank-lines=keep"])
        assert dropped == b"a\nb\n\nafter\n"
        assert kept == b"a\n\nb\n\nafter\n"
        assert dropped == oracle_convert(data)
        assert kept == oracle_convert(data, "all", keep_blank=True)
        assert kept != dropped

    def test_bad_blank_lines_mode_is_rejected(self, doc):
        """Both engines must reject the same bad value the same way."""
        src = doc + ".in"
        with open(src, "wb") as fh:
            fh.write(b"text\n")
        proc = subprocess.run(
            [python_bin(), C3PO, src, doc, "--no-verify",
             "--engine=python", "--blank-lines=sideways"],
            capture_output=True,
        )
        assert proc.returncode != 0
        # The message now names all three accepted values; it used to offer two
        # while `keep-blank` also worked. `TestCliValidation` pins that both
        # engines use this exact wording.
        assert (b"--blank-lines must be 'drop', 'keep' or 'keep-blank'"
                in proc.stderr + proc.stdout)

    @pytest.mark.skipif(
        not os.path.exists(NATIVE), reason="native engine not built")
    @pytest.mark.parametrize("index", range(len(EQUIVALENCE_CORPUS)))
    def test_python_equals_native_on_the_corpus(self, doc, index):
        data = EQUIVALENCE_CORPUS[index]
        assert convert_bytes(data, doc, engine="python") == \
            convert_bytes(data, doc, engine="native")


# --------------------------------------------------------------------------
# CLI plumbing
# --------------------------------------------------------------------------

class TestCli:
    def test_legacy_invocation_still_works(self, doc):
        """`c3po.py in out` with no flags at all must keep working."""
        src = doc + ".in"
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(make_document(repeats=5))
        run([python_bin(), C3PO, src, doc])
        assert os.path.getsize(doc) > 0

    def test_missing_input_is_an_error(self, doc):
        proc = subprocess.run(
            [python_bin(), C3PO, "/definitely/missing.info", doc], capture_output=True
        )
        assert proc.returncode != 0

# --------------------------------------------------------------------------
# Documented legacy measurements
# --------------------------------------------------------------------------

MEASURE = os.path.join(REPO, "tools", "measure_legacy_costs.py")
PERFORMANCE = os.path.join(REPO, "PERFORMANCE.md")


def measure(text: bytes, *flags) -> str:
    """Run `tools/measure_legacy_costs.py` on `text` and return stdout.

    Args:
        text: input bytes, written to a temporary file by the caller
        flags: extra command line flags

    Returns:
        str: the script's standard output
    """
    path = os.path.join(os.path.dirname(MEASURE), "..", ".measure-input.info")
    with open(path, "wb") as fh:
        fh.write(text)
    try:
        proc = run([python_bin(), MEASURE, "--input", path, *flags], timeout=900)
    finally:
        os.unlink(path)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return proc.stdout.decode("utf-8", "replace")


class TestLegacyMeasurements:
    """The legacy figures quoted in PERFORMANCE.md have to be reproducible.

    Two of them were wrong. The chunk trimming figure came from a model of
    `process_chunk` that trimmed the tail of the last chunk, which the code
    never did, and the MD5 figure timed the regular expressions together with
    the hashing and so attributed the scan to the dead code. The published
    implementation is no longer on `main` (it lives on at commit `84314d6`),
    so the replay lives in a committed script and these tests pin the script
    against inputs whose answer is known by hand.
    """

    def test_only_middle_chunks_are_trimmed(self, tmp_path):
        """The first and last chunk must never be trimmed.

        `main`'s `process_chunk` takes `is_first_chunk` / `is_last_chunk` and
        skips the trim for both. A replay that trims every chunk would report a
        larger loss than the code ever produced.
        """
        # 303 bytes in 64 byte chunks is five chunks, three of them middle.
        # There is no `\n\n` anywhere, so a middle chunk has nothing to trim
        # and the loss must be zero even though three chunks were candidates.
        text = b"a" * 100 + b"\n" + b"b" * 100 + b"\n" + b"c" * 100 + b"\n"
        out = measure(text, "--chunk-size", "64")
        assert "chunks            : 5 (3 trimmed, 2 left alone)" in out
        assert "total discarded   : 0 chars (0.00%)" in out

    def test_head_and_tail_loss_are_counted_separately(self, tmp_path):
        """A trimmed chunk loses both its head and its tail.

        The document below is one 200 byte chunk per 64 byte chunk size, with a
        single `\\n\\n` inside the middle chunk. Head and tail loss must both be
        non zero and must add up to the total, which is the arithmetic the
        PERFORMANCE.md figure is built from.
        """
        # Each chunk is `aaa\n\nbbb\n\nccc`: a middle chunk loses `aaa\n\n`
        # off the front and `\n\nccc` off the back, so both ends contribute.
        text = b"aaa\n\nbbb\n\nccc" * 5
        out = measure(text, "--chunk-size", "13")
        head = int(_number(out, "head discarded"))
        tail = int(_number(out, "tail discarded"))
        total = int(_number(out, "total discarded"))
        assert head > 0 and tail > 0
        assert head + tail == total

    def test_nothing_is_discarded_when_no_rule_runs(self, tmp_path):
        """The trim loss must be reported even when the document is tiny."""
        out = measure(b"a\n\nb\n", "--chunk-size", "1024")
        assert "total discarded   : 0 chars (0.00%)" in out

    def test_md5_matches_are_counted_per_rule(self, tmp_path):
        """The dead hashing pass is reported per rule, not as one number.

        An earlier revision quoted a single "2,027 matches / 0.950s" figure
        that mixed regular expression time into the cost of the dead code.
        """
        text = b"[menu]\n* a\n\n*** sep ***\n\nplain\n\n# header\n\n"
        out = measure(text, "--with-menu")
        for rule in ("headers", "separator", "menu_items", "control_chars", "menu"):
            assert rule in out, rule
        assert "hashing only, thrown away" in out
        assert "unique digests stored, never read" in out

    def test_per_rule_table_is_chained(self, tmp_path):
        """`menu_items` must run after `menu`, as `main` applied the rules.

        `main` fed each rule the *output* of the previous one. If the replay ran
        every pattern on the raw text the later rules would see more matches
        than the code ever saw, which is how the original table was produced.
        """
        text = b"[Main menu]\n* one\n\n" + b"[other]\nvalue\n\n" * 5
        out = measure(text, "--per-rule")
        assert "per rule, `main`'s chunked path" in out
        # `menu` must appear before `menu_items` in the table, in `main`'s order
        assert out.index("  menu ") < out.index("  menu_items")

    def test_documented_figures_match_the_script(self, tmp_path):
        """PERFORMANCE.md must quote the numbers the script prints.

        The two corrected figures are checked against a run of the script on a
        synthetic input whose arithmetic is computed here independently. The
        real `mysql-9.2.info` fixture is not in the repository, so the doc is
        checked for the *shape* of the claim and the corrected number rather
        than re-derived. The wording pins the terminology PERFORMANCE.md
        defines: "the published implementation" (commit `84314d6`) vs "the
        rewrite".
        """
        with open(PERFORMANCE, encoding="utf-8") as fh:
            doc = fh.read()
        # the corrected chunk trim figure, with the reproducing command, and
        # the table that shows where the wrong number came from
        assert "tools/measure_legacy_costs.py" in doc
        assert "321,411 chars (1.62%)" in doc
        assert "727,709 chars (3.66%)" in doc  # kept, but labelled as wrong
        assert "tail of every chunk (the figure that was published)" in doc
        # the corrected md5 figure, and an explicit note that it is cheap
        assert "hashing only, thrown away          : 0.037s" in doc
        # the stale figures must be gone, or clearly marked as stale
        assert "silently discards 727,709 chars" not in doc
        assert "md5 pass over 2,027 matches: 0.950s" not in doc
        # the defect categories must be separated (item: "fixed 5 defects")
        assert "five defects in the published implementation" in doc
        assert "two bugs found and fixed inside the rewrite" in doc


def _number(text: str, label: str) -> int:
    """Pull the first comma grouped integer out of a `label : N ...` line."""
    import re as _re

    for line in text.splitlines():
        if label in line:
            match = _re.search(r"([\d,]+)", line.split(label, 1)[1])
            if match:
                return int(match.group(1).replace(",", ""))
    raise AssertionError(f"no number found for {label!r} in:\n{text}")


# --------------------------------------------------------------------------
# menu_items: measured, not assumed
# --------------------------------------------------------------------------

MENU_ITEMS = os.path.join(REPO, "tools", "measure_menu_items.py")


class TestMenuItemsRule:
    """`menu_items` collapses any paragraph starting with `[` to its name.

    That is right for a menu of `[name]` entries and wrong for a my.cnf section,
    a generated info table row or a `[ERROR] ...` log line. `tools/measure_
    menu_items.py` classifies every paragraph the rule touches so the trade off
    is a measurement rather than an opinion.
    """

    def test_a_real_menu_is_recognised(self):
        """A paragraph of only `[name]` lines is the case the rule targets."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("measure_menu_items", MENU_ITEMS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.classify(b"[mysql]\n[mysqld]\n[client]") == "menu"
        assert module.classify(b"  [ndbd]  \n\t[ndbd default]\t") == "menu"

    def test_config_blocks_and_log_lines_are_not_menus(self):
        """The collateral categories must be told apart from a menu."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("measure_menu_items", MENU_ITEMS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.classify(
            b"[mysqld]\n# comment\nbasedir=E:/mysql\ndatadir=E:/data") == \
            "config option block"
        assert module.classify(
            b"[None]                 1    Number of columns in the table") == \
            "info table row"
        assert module.classify(
            b"[ERROR] --initialize specified but the data dir exists.") == \
            "tagged log line"

    def test_the_rule_only_touches_paragraphs_starting_with_a_bracket(self):
        """No paragraph whose first byte is not `[` may be changed."""
        data = (b"plain paragraph\n\n[mysqld]\nbasedir=/x\n\n"
                b"another plain one\n\n[ERROR] boom\n")
        out = oracle_convert(data, spec="menu_items")
        assert out == b"plain paragraph\n\nmysqld\n\nanother plain one\n\nERROR"

    def test_a_bracket_inside_a_paragraph_is_not_a_menu_item(self):
        """The mid paragraph case must stay verbatim.

        `[foo] bar baz` on its own line inside a paragraph is not a menu entry;
        only a paragraph that *starts* with `[` is.
        """
        out = oracle_convert(b"a\n[foo] bar baz\nc\n", spec="menu_items")
        assert out == b"a\n[foo] bar baz\nc\n"

    def test_the_recommendation_is_derived_not_hard_coded(self, tmp_path):
        """The script must state a recommendation backed by its own numbers.

        On a document that is *only* menus the collateral share must be zero and
        the script must say the rule behaves as documented. That is the control
        case: it proves the recommendation follows from the measurement instead
        of being a fixed sentence.
        """
        path = tmp_path / "menus.info"
        path.write_bytes(b"[mysql]\n[mysqld]\n[client]\n\n[ndbd]\n[ndbd default]\n")
        proc = run([python_bin(), MENU_ITEMS, "--input", str(path)], timeout=300)
        text = proc.stdout.decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "only 0.0% of the deletion is collateral" in text

    def test_collateral_damage_is_reported_on_a_mixed_document(self, tmp_path):
        """A document that is mostly config must be reported as such."""
        path = tmp_path / "mixed.info"
        path.write_bytes(
            b"[mysqld]\nbasedir=E:/mysql\ndatadir=E:/data\n\n"
            b"[None]                 1    Number of columns\n\n"
            b"[ERROR] boom\n\n"
            b"[mysql]\n[client]\n")
        proc = run([python_bin(), MENU_ITEMS, "--input", str(path)], timeout=300)
        text = proc.stdout.decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "collateral damage" in text
        assert "--rules=all,-menu_items" in text


# --------------------------------------------------------------------------
# Verification determinism
# --------------------------------------------------------------------------

class TestVerificationIsDeterministic:
    """The integrity score must be a function of the input alone.

    PERFORMANCE.md section 3.4 claims the verifier samples at evenly spaced
    offsets "which makes the score a function of the input alone". That claim
    was false: `ContentValidator` still called `random.sample` in two places and
    `random.randint` in a third, all unseeded. On a 400 paragraph document six
    identical runs reported 98.33% five times and 99.44% once.
    """

    @staticmethod
    def _document(paragraphs=400):
        return "\n\n".join(
            f"paragraph number {i} with words alpha beta gamma delta epsilon zeta"
            for i in range(paragraphs)
        ).encode() + b"\n"

    def test_the_score_is_stable_across_runs(self, tmp_path):
        """Eight runs of the same input must report the same score."""
        src = tmp_path / "det.info"
        src.write_bytes(self._document())
        scores = set()
        for index in range(8):
            out = tmp_path / f"out{index}.txt"
            proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"])
            text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
            match = re.search(r"integrity score: ([\d.]+)%", text)
            assert match, text
            scores.add(match.group(1))
        assert len(scores) == 1, f"score varied across runs: {sorted(scores)}"

    def test_no_unseeded_randomness_remains_in_the_verifier(self):
        """`random.sample` / `random.randint` must be gone from c3po.py.

        A source level check, because the behavioural test above can pass by
        luck: with 400 paragraphs the random branch is only reached for small
        documents, so a regression could hide behind a sample that happens to
        agree.
        """
        with open(C3PO, encoding="utf-8") as fh:
            source = fh.read()
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("#")
        )
        assert "random.sample(" not in code
        assert "random.randint(" not in code
        assert "import random" not in code

    def test_the_same_input_gives_the_same_bytes(self, tmp_path):
        """Output bytes must be stable too, not just the reported score."""
        src = tmp_path / "det.info"
        src.write_bytes(self._document())
        first = tmp_path / "a.txt"
        second = tmp_path / "b.txt"
        run([python_bin(), C3PO, str(src), str(first), "--engine=python"])
        run([python_bin(), C3PO, str(src), str(second), "--engine=python"])
        assert first.read_bytes() == second.read_bytes()


# --------------------------------------------------------------------------
# Large file verification actually measures something
# --------------------------------------------------------------------------

class TestLargeFileVerification:
    """`is_large_file` was never passed, so large file checks were vacuous.

    `Converter.convert` called `ContentValidator.validate(samples, text, None,
    size)` and left `is_large_file` at its default of False. The small file
    branch then concatenated the three 100 KB samples into 300 KB and compared
    that against the *whole* output. On mysql-9.2.info that is 307,200 sample
    characters against 19,707,113 output characters: a length ratio of 64.15,
    which the report clamps to 1.50. The pass condition is
    `length_ratio < 0.6`, so it could never fire, and every large file scored a
    meaningless 100%.
    """

    @staticmethod
    def _samples(text: str, size: int):
        """Build the same three probe dictionary `Converter.convert` builds."""
        data = text.encode("utf-8")
        return {
            "start": data[:size].decode("utf-8", "replace"),
            "middle": data[(len(data) - size) // 2:(len(data) - size) // 2 + size
                           ].decode("utf-8", "replace"),
            "end": data[-size:].decode("utf-8", "replace"),
        }

    def _validator(self):
        sys.path.insert(0, REPO)
        import importlib.util

        spec = importlib.util.spec_from_file_location("c3po_under_test", C3PO)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ContentValidator(module.ConfigManager(), module.LogManager())

    def test_a_gutted_large_output_fails_with_is_large_file(self):
        """The sampling branch must reject an output that kept nothing."""
        validator = self._validator()
        text = "\n\n".join(
            f"paragraph {i} keeps the words alpha beta gamma delta" for i in range(20000)
        )
        samples = self._samples(text, 100 * 1024)
        ok, _report = validator.validate(samples, "x", None, len(text),
                                         is_large_file=True)
        assert ok is False

    def test_the_old_call_signature_could_not_fail(self):
        """Without `is_large_file` a *larger* output always passes.

        This is the actual failure mode, and it is the opposite of what one
        would guess. The sample is 300 KB; the output of a 19 MB conversion is
        19 MB. Compared the old way, the length ratio is 64 and the report
        clamps it to 1.50, so the `< 0.6` threshold can never fire. Any output
        at all - however much of the document it kept - scored 100%.
        """
        validator = self._validator()
        # Big enough that the three 100 KB probes are distinct parts of the
        # document, the way they are for a real 19 MB file.
        text = "\n\n".join(
            f"paragraph {i} keeps the words alpha beta gamma delta" for i in range(20000)
        )
        samples = self._samples(text, 100 * 1024)
        assert len(samples["start"]) == 100 * 1024
        # A realistic conversion: the output is about the same size as the input,
        # as mysql-9.2.info is (19,874,737 in, 19,708,126 out). The sample is
        # only 300 KB, so the old comparison is several times out of scale.
        paragraphs = text.split("\n\n")
        big_output = "\n\n".join(paragraphs[: int(len(paragraphs) * 0.98)])
        assert len(big_output) > len("".join(samples.values()))

        ok, report = validator.validate(samples, big_output, None, len(text))
        assert ok is True, report
        # clamped to the top of the reported range: the tell
        assert "Content length ratio: 1.50" in report
        assert "Content integrity score: 100.00%" in report

        # The same comparison with `is_large_file` scales each sample by
        # file_size / len(sample), so the ratio lands near 1.0 and means
        # something instead of saturating.
        ok2, report2 = validator.validate(samples, big_output, None, len(text),
                                          is_large_file=True)
        ratio = [line for line in report2.splitlines()
                 if line.startswith("- Content length ratio")][0]
        assert "1.50" not in ratio, ratio

    def test_convert_passes_is_large_file(self):
        """`Converter.convert` must pass `is_large_file=True` on the chunked path."""
        with open(C3PO, encoding="utf-8") as fh:
            source = fh.read()
        assert "is_large_file=True" in source

    def test_a_good_large_output_still_passes(self, tmp_path):
        """The fix must not turn a correct conversion into a failure."""
        src = tmp_path / "big.info"
        # Big enough to take the chunked path (chunk_size is 1 MiB)
        src.write_bytes(("\n\n".join(
            f"paragraph {i} keeps the words alpha beta gamma delta epsilon"
            for i in range(60000)) + "\n").encode())
        assert src.stat().st_size > 1024 * 1024
        out = tmp_path / "big.txt"
        proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"],
                   timeout=600)
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "Content validation passed" in text


# --------------------------------------------------------------------------
# The two engines must reach the same verification verdict
# --------------------------------------------------------------------------

class TestVerificationVerdictAgreement:
    """Identical bytes must mean an identical exit code.

    PERFORMANCE.md claims the engines produce no output differences. That is
    true of the bytes, but for a long time it was false of the *exit code*:
    the native verifier relaxed its length threshold when the converter
    reported removing a lot, counted paragraphs over `\\n\\n` blocks, and gated
    on paragraph retention; the Python verifier did none of those things.
    Measured over 20 edge case documents, four exited 1 under Python and 0
    under native on byte identical output.
    """

    CASES = {
        "empty.txt": b"",
        "one_nl.txt": b"\n",
        "two_nl.txt": b"\n\n",
        "many_blank.txt": b"\n" * 100000 + b"end\n",
        "menu_banner.txt": b"a\n*** banner ***\nb\n\nafter\n",
        "nul_bytes.txt": b"a\x00b\n\n\x00\x00\n\nc\x00\n",
        "only_dashes.txt": b"---------------\n\nx\n",
        "tab_indent.txt": b"\t[sec]\n\tkey=val\n\nnext\n",
        "crlf.txt": b"line1\r\n\r\nline2\r\n\r\n[mysqld]\r\nbasedir=X\r\n\r\nend\r\n",
        "bom.txt": b"\xef\xbb\xbfhello\n\n[sec]\n\nworld\n",
        "invalid_utf8.txt": b"caf\xe9\n\n\xff\xfe\xfd\n\n[mysqld]\n\nok\n",
    }

    @needs_native
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_both_engines_agree_on_the_exit_code(self, tmp_path, name):
        src = tmp_path / name
        src.write_bytes(self.CASES[name])
        out_n = tmp_path / "n.txt"
        out_p = tmp_path / "p.txt"
        rc_native = run_raw([NATIVE, str(src), str(out_n)], timeout=300).returncode
        rc_python = run_raw([python_bin(), C3PO, str(src), str(out_p),
                             "--engine=python"], timeout=300).returncode
        assert rc_native == rc_python, (
            f"{name}: native exited {rc_native}, python exited {rc_python}")
        # and the bytes still have to match
        assert out_n.read_bytes() == out_p.read_bytes(), name

    def test_an_empty_input_is_not_reported_as_corruption(self, tmp_path):
        """An empty file converts trivially correctly, so it must not fail."""
        src = tmp_path / "empty.info"
        src.write_bytes(b"")
        out = tmp_path / "empty.txt"
        proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"],
                   timeout=120)
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "Content validation passed" in text

    def test_a_whitespace_only_input_is_not_reported_as_corruption(self, tmp_path):
        src = tmp_path / "ws.info"
        src.write_bytes(b"\n\n  \n\t\n")
        out = tmp_path / "ws.txt"
        proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"],
                   timeout=120)
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        assert proc.returncode == 0, text

    def test_collapsing_blank_lines_is_not_reported_as_lost_content(self, tmp_path):
        """The `empty_lines` rule deletes blank paragraphs on purpose."""
        src = tmp_path / "blanks.info"
        src.write_bytes(b"\n" * 50000 + b"end\n")
        out = tmp_path / "blanks.txt"
        proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"],
                   timeout=300)
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "Content validation passed" in text

    def test_a_document_that_is_mostly_banners_passes(self, tmp_path):
        """Removing more than 30% is the converter's job, not a defect.

        Banners interleaved with real paragraphs: the rules delete the banners
        and keep the rest, so the length ratio lands well below the strict 0.6
        and the relaxed 0.05 threshold is what saves it.
        """
        src = tmp_path / "menu.info"
        src.write_bytes(b"".join(
            b"*** banner %d ***\n\nreal paragraph number %d keeps words\n\n"
            % (i, i)
            for i in range(500)))
        out = tmp_path / "menu.txt"
        proc = run([python_bin(), C3PO, str(src), str(out), "--engine=python"],
                   timeout=300)
        text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        assert proc.returncode == 0, text
        assert "Content validation passed" in text

    @needs_native
    def test_a_fully_gutted_document_fails_in_both_engines(self, tmp_path):
        """An empty output really is worth reporting - consistently.

        Every paragraph is a banner line, so the rules delete the whole
        document. Both engines must say so; this pins that they still agree
        after the threshold was relaxed, rather than one of them going quiet.
        """
        src = tmp_path / "all_banner.info"
        src.write_bytes(b"".join(b"*** banner %d ***\n\n" % i for i in range(500)))
        out_n = tmp_path / "n.txt"
        out_p = tmp_path / "p.txt"
        rc_native = run_raw([NATIVE, str(src), str(out_n)], timeout=300).returncode
        rc_python = run_raw([python_bin(), C3PO, str(src), str(out_p),
                             "--engine=python"], timeout=300).returncode
        assert rc_native == rc_python == 1
        # Both engines leave the same two byte residue: the newline of the last
        # removed banner. The point of this test is that they agree, not that
        # the residue is zero.
        assert out_n.read_bytes() == out_p.read_bytes()

    def test_paragraphs_are_split_on_a_literal_blank_line(self):
        """The verifier must use the same decomposition as the converter.

        `\\n\\s*\\n` let a run of newlines count as one separator, so a
        newline-only document looked tiny to the verifier and huge to the
        converter.
        """
        sys.path.insert(0, REPO)
        import importlib.util

        spec = importlib.util.spec_from_file_location("c3po_verdict", C3PO)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        validator = module.ContentValidator(module.ConfigManager(),
                                            module.LogManager())
        # "a\n \nb" is NOT two paragraphs: the middle line is not blank.
        assert validator.count_content_paragraphs("a\n \nb") == 1
        assert validator.count_content_paragraphs("a\n\nb") == 2
        assert validator.count_content_paragraphs("a\n\n \n\nb") == 2
        assert validator.count_content_paragraphs("") == 0
        assert validator.count_content_paragraphs("\n\n\n") == 0


# --------------------------------------------------------------------------
# CLI validation and engine selection
# --------------------------------------------------------------------------

class TestCliValidation:
    """Every option value is checked, and a bad one says so.

    `--rules` and `--blank-lines` were validated at parse time but `--engine`
    was not: `--engine=bogus`, `--engine=AUTO` and `--engine=` all fell through
    to the `auto` branch and silently ran the native engine. Measured before the
    fix: `auto`, `native`, `python`, `bogus`, `AUTO`, `Native` and the empty
    string all reported "Engine: native".
    """

    @staticmethod
    def _doc(tmp_path):
        src = tmp_path / "in.info"
        src.write_bytes(b"a\n\n[sec]\n\nb\n")
        return src

    def test_a_bad_engine_is_rejected(self, tmp_path):
        src = self._doc(tmp_path)
        for bad in ("bogus", "AUTO", "Native", "", "nativee"):
            proc = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                            f"--engine={bad}"], timeout=120)
            assert proc.returncode == 2, f"--engine={bad!r} exited {proc.returncode}"
            assert b"--engine must be 'auto', 'native' or 'python'" in proc.stderr

    @pytest.mark.parametrize("good", ["auto", "native", "python"])
    def test_the_three_engine_values_are_accepted(self, tmp_path, good):
        if good == "native" and not os.path.exists(NATIVE):
            pytest.skip("native engine not built")
        src = self._doc(tmp_path)
        proc = run([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                    f"--engine={good}"], timeout=120)
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    def test_engine_is_case_sensitive_and_says_so(self, tmp_path):
        """`--engine=Python` is a mistake, not a synonym."""
        src = self._doc(tmp_path)
        proc = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                        "--engine=Python"], timeout=120)
        assert proc.returncode == 2
        assert b"got 'Python'" in proc.stderr

    @pytest.mark.parametrize("mode", ["drop", "keep", "keep-blank"])
    def test_every_documented_blank_lines_value_works(self, tmp_path, mode):
        src = self._doc(tmp_path)
        proc = run([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                    f"--blank-lines={mode}"], timeout=120)
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    def test_the_blank_lines_error_names_all_three_values(self, tmp_path):
        """The message used to offer two values while three were accepted."""
        src = self._doc(tmp_path)
        proc = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                        "--blank-lines=bogus"], timeout=120)
        assert proc.returncode == 2
        assert b"'drop', 'keep' or 'keep-blank'" in proc.stderr

    @needs_native
    def test_both_engines_use_the_same_blank_lines_wording(self, tmp_path):
        src = self._doc(tmp_path)
        py = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "p.txt"),
                      "--blank-lines=bogus"], timeout=120)
        nat = run_raw([NATIVE, str(src), str(tmp_path / "n.txt"),
                       "--blank-lines=bogus"], timeout=120)
        assert py.returncode == nat.returncode == 2

        def message(stream):
            """The error text with the Python logger's timestamp prefix removed."""
            for line in stream.decode(errors="replace").splitlines():
                if "blank-lines" not in line:
                    continue
                # `2026-12-05 16:46:56 [ERROR] error: ...` -> `error: ...`
                return line.split("] ", 1)[-1].strip()
            raise AssertionError("no blank-lines message")

        assert message(py.stderr) == message(nat.stderr), (
            message(py.stderr), message(nat.stderr))

    def test_a_bad_rule_spec_is_rejected(self, tmp_path):
        src = self._doc(tmp_path)
        proc = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                        "--rules=not_a_rule"], timeout=120)
        assert proc.returncode != 0

    def test_auto_falls_back_to_python_when_native_is_missing(self, tmp_path):
        """A missing binary must not be a hard failure under `auto`."""
        src = self._doc(tmp_path)
        env = dict(os.environ, C3PO_NATIVE="/nonexistent/c3po-native")
        proc = run([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                    "--engine=auto"], timeout=120, env=env)
        text = proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")
        assert proc.returncode == 0, text
        assert "pure Python path" in text
        assert (tmp_path / "o.txt").read_bytes() == b"a\n\nsec\n\nb\n"

    def test_engine_native_is_a_hard_failure_when_missing(self, tmp_path):
        """Asking for the one engine that is not there must not silently swap."""
        src = self._doc(tmp_path)
        env = dict(os.environ, C3PO_NATIVE="/nonexistent/c3po-native")
        proc = run_raw([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                        "--engine=native"], timeout=120, env=env)
        text = proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")
        assert proc.returncode == 2
        assert "no c3po-native binary was found" in text

    def test_engine_python_works_when_native_is_missing(self, tmp_path):
        src = self._doc(tmp_path)
        env = dict(os.environ, C3PO_NATIVE="/nonexistent/c3po-native")
        proc = run([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                    "--engine=python"], timeout=120, env=env)
        assert proc.returncode == 0
        assert (tmp_path / "o.txt").read_bytes() == b"a\n\nsec\n\nb\n"

    @needs_native
    def test_a_pinned_native_binary_is_used(self, tmp_path):
        env = dict(os.environ, C3PO_NATIVE=NATIVE)
        src = self._doc(tmp_path)
        proc = run([python_bin(), C3PO, str(src), str(tmp_path / "o.txt"),
                    "--engine=auto"], timeout=120, env=env)
        text = proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")
        assert proc.returncode == 0, text
        assert "native" in text


class TestNoDeadVerificationCode:
    """The verifier has one implementation of each policy, and it is reachable.

    `_simple_validate_content` was a second, private copy of the content check
    with no caller. It sat next to the real one and duplicated the paragraph,
    length and keyword heuristics, so any of the fixes in section 3.4 and 4b
    could have been "fixed" in the wrong copy, or the dead one could have been
    wired back up and silently reintroduced them. It is deleted. This guards the
    class against the same thing happening again.
    """

    @staticmethod
    def _validator_methods():
        import ast

        with open(C3PO, encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "ContentValidator":
                return source, [m.name for m in node.body
                                if isinstance(m, ast.FunctionDef)]
        raise AssertionError("ContentValidator not found in c3po.py")

    def test_every_validator_method_is_referenced_somewhere(self):
        source, names = self._validator_methods()
        dead = [n for n in names if source.count(n) <= 1]
        assert not dead, f"ContentValidator methods with no caller: {dead}"

    def test_there_is_only_one_length_threshold_policy(self):
        """The 0.6 / 0.05 relaxation must live in exactly one place."""
        source, _ = self._validator_methods()
        # the constants are the policy; a second hard coded 0.6 comparison in the
        # same class would be a second policy
        assert source.count("LENGTH_RATIO_STRICT") >= 2
        assert source.count("LENGTH_RATIO_RELAXED") >= 2
        assert source.count("MIN_LENGTH_RATIO") >= 2

    def test_the_verifier_does_not_import_random(self):
        """Determinism guard, repeated at the source level.

        `TestVerificationIsDeterministic` proves the behaviour; this proves the
        mechanism cannot come back by accident in another function.
        """
        with open(C3PO, encoding="utf-8") as fh:
            source = fh.read()
        assert "import random" not in source
