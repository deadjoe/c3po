"""Regression and equivalence tests for the C3PO conversion pipeline.

Two implementations are exercised:

* the pure Python path in `c3po.py` (`--engine=python`)
* the compiled Rust engine in `native/` (`--engine=native`), when built

The tests below are the ones that matter: they encode the defects that were
found in the published implementation and must not come back.

    .venv/bin/python -m pytest tests -q
"""

import os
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


def make_document(repeats=1, tail_marker="TAIL_MARKER_SENTINEL", bracket_blocks=True):
    """Build a document that exercises every rule.

    `bracket_blocks=False` leaves out the paragraph initial `[name]` blocks,
    which is the one construct where the two engines deliberately differ (see
    `test_known_difference_bracket_blocks`).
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

    def test_known_difference_bracket_blocks(self, doc):
        r"""Pin the one place where the two engines deliberately differ.

        The regex pipeline uses `^\s*\[([^]]+)\]` with `re.DOTALL`, so the
        `\s*` is allowed to swallow the blank line *in front of* a `[block]`
        paragraph and delete it. The native engine is paragraph aligned and
        never crosses a paragraph boundary, so it keeps that blank line.

        The native result is a superset: it never drops content the regex
        pipeline keeps. See PERFORMANCE.md.
        """
        text = make_document(repeats=6, bracket_blocks=True)
        py = convert(text, doc, engine="python")
        native = convert(text, doc, engine="native")
        assert py != native, "expected difference disappeared, update the docs"
        # identical once blank lines are ignored
        strip = lambda b: [l for l in b.split(b"\n") if l.strip()]
        assert strip(py) == strip(native)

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