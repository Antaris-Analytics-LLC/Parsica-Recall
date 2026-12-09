"""Tests for the release step: which question set is current, how the versions gate reads a
set's sealed half, relint_set.py, which re-lints a frozen set in place when a release makes
it current and runs its reference adapters again when the result line changes, and the
result lines and calibration numbers this repository commits, each held to the spec and to
the file it came from. Standard library only, like the rest of the suite."""

import contextlib
import io
import glob
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parsica_recall import lint_validator as lv  # noqa: E402
from parsica_recall import recall_common as rc  # noqa: E402
from parsica_recall import reference_adapters as ra  # noqa: E402
from parsica_recall import relint_set as rs  # noqa: E402
from parsica_recall import run_benchmark as rb  # noqa: E402
import test_generate as tg  # noqa: E402  (the generator's fake model and toolbox corpus)
from test_recall import make_question, make_record  # noqa: E402

SET_FILES = ("questions.json", "corpus.jsonl", "manifest.json", "lint_report.json")


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class CurrentSetTests(unittest.TestCase):
    def test_v11_is_the_current_set_and_its_sealed_half_counts_as_it(self):
        self.assertEqual(rc.CURRENT_QSET, "v11")
        self.assertTrue(rc.is_current_qset("v11"))
        self.assertTrue(rc.is_current_qset("v11" + rc.SEALED_SUFFIX))
        for other in ("v10", "v11-sealed-2", "v11x", "V11", "", None):
            self.assertFalse(rc.is_current_qset(other), other)

    def test_the_runner_and_the_lint_default_to_the_current_set(self):
        self.assertEqual(rb.DEFAULT_QSET_DIR, os.path.join(REPO, "data", "v11"))
        self.assertEqual(lv.DEFAULT_QSET_DIR, os.path.join(REPO, "data", "v11"))
        self.assertTrue(os.path.isfile(os.path.join(rb.DEFAULT_QSET_DIR, "questions.json")))

    def test_the_oracle_reads_the_current_set_when_no_question_file_is_named(self):
        saved = os.environ.pop("RECALL_QFILE", None)
        self.addCleanup(lambda: os.environ.__setitem__("RECALL_QFILE", saved) if saved is not None else None)
        workspace = tempfile.mkdtemp(prefix="recall-oracle-")
        self.addCleanup(shutil.rmtree, workspace, True)
        oracle = ra.OracleAdapter()
        oracle.setup(workspace, "file")
        questions = read_json(os.path.join(REPO, "data", rc.CURRENT_QSET, "questions.json"))
        self.assertEqual(set(oracle.gold), {q["question"] for q in questions})


class VersionsGateTests(unittest.TestCase):
    """GATE_VERSIONS_MATCH takes the current set and its sealed half, and nothing else."""

    README = (f"Current question set: {rc.CURRENT_QSET}. Harness {rc.HARNESS_VERSION}. "
              f"The schema has {len(rc.CATEGORIES)} categories.")

    def setUp(self):
        with open(lv.DEFAULT_SPEC, encoding="utf-8") as f:
            self.spec = json.load(f)
        texts = [f"memory number {i} about subject{i} and nothing else much" for i in range(12)]
        texts[3] = "the backup job runs every night at two in the morning"
        self.records = [make_record(t) for t in texts]
        self.question = make_question("q1", "when does the backup job run", "two in the morning", [texts[3]])

    def gate(self, version, readme=README):
        rep = lv.lint([self.question], self.records, self.spec, readme_text=readme, qset_version=version)
        return next(g for g in rep["gates"] if g["id"] == "GATE_VERSIONS_MATCH")

    def test_the_current_set_passes(self):
        self.assertTrue(self.gate(rc.CURRENT_QSET)["passed"])

    def test_the_sealed_half_of_the_current_set_passes(self):
        self.assertTrue(self.gate(rc.CURRENT_QSET + rc.SEALED_SUFFIX)["passed"])

    def test_another_set_fails_and_the_message_names_both_forms(self):
        gate = self.gate("v10")
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["detail"]["problems"],
                         [f"question set is v10, harness expects {rc.CURRENT_QSET} "
                          f"(or its sealed half, {rc.CURRENT_QSET}{rc.SEALED_SUFFIX})"])
        self.assertFalse(self.gate(rc.CURRENT_QSET + rc.SEALED_SUFFIX + "-2")["passed"])

    def test_a_readme_that_does_not_name_the_current_set_fails(self):
        gate = self.gate(rc.CURRENT_QSET, readme=f"Harness {rc.HARNESS_VERSION}. {len(rc.CATEGORIES)} categories.")
        self.assertFalse(gate["passed"])
        self.assertIn("README does not state the question-set version", gate["detail"]["problems"][0])

    def test_the_repository_readme_states_the_current_set(self):
        with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertTrue(self.gate(rc.CURRENT_QSET, readme=readme)["passed"])


class RelintShippedTests(unittest.TestCase):
    """The committed v11 halves are exactly what relint_set.py writes: the release re-ran the
    lint, rewrote each half's lint report and the lint block and status of its manifest, and
    changed nothing else. The byte-for-byte check lints 727 questions against 10,000 records
    twice, about 14 minutes, so it runs only with RECALL_SLOW_TESTS=1; the other checks read
    the committed files and run every time."""

    PUBLIC, SEALED = os.path.join("data", "v11"), os.path.join("sealed", "v11-sealed")

    def setUp(self):
        if not os.path.isfile(os.path.join(REPO, self.PUBLIC, "questions.json")):
            self.skipTest(f"{self.PUBLIC} not built")
        # The sealed half is never published: a tree without it checks the public half alone.
        self.sealed_held = os.path.isfile(os.path.join(REPO, self.SEALED, "questions.json"))
        self.HALVES = (self.PUBLIC, self.SEALED) if self.sealed_held else (self.PUBLIC,)
        self.tmp = tempfile.mkdtemp(prefix="recall-relint-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def copy_half(self, half):
        src = os.path.join(REPO, half)
        dst = os.path.join(self.tmp, os.path.basename(half))
        os.makedirs(dst)
        for name in SET_FILES:
            shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
        return src, dst

    @unittest.skipUnless(os.environ.get("RECALL_SLOW_TESTS"),
                         "set RECALL_SLOW_TESTS=1 to re-lint both v11 halves (about 7 minutes each)")
    def test_relint_reproduces_both_halves_byte_for_byte(self):
        for half in self.HALVES:
            src, dst = self.copy_half(half)
            before = {name: read_bytes(os.path.join(dst, name)) for name in SET_FILES}
            out = rs.relint(dst)
            self.assertEqual(out["status"], "interim", half)
            self.assertEqual(out["failed_gates"], ["GATE_CATEGORY_MINIMUMS"], half)
            self.assertEqual(out["items_with_errors"], 0, half)
            for name in SET_FILES:
                self.assertEqual(read_bytes(os.path.join(dst, name)), read_bytes(os.path.join(src, name)), (half, name))
                self.assertEqual(read_bytes(os.path.join(dst, name)), before[name], (half, name))

    def test_both_manifests_say_the_versions_gate_passes_and_why_the_set_is_interim(self):
        for half in self.HALVES:
            m = read_json(os.path.join(REPO, half, "manifest.json"))
            gates = {g["id"]: g["passed"] for g in m["lint"]["gates"]}
            self.assertTrue(gates["GATE_VERSIONS_MATCH"], half)
            self.assertFalse(gates["GATE_CATEGORY_MINIMUMS"], half)
            self.assertEqual(m["lint"]["failed_gates"], ["GATE_CATEGORY_MINIMUMS"], half)
            self.assertEqual((m["status"], m["standard_eligible"]), ("interim", False), half)
            self.assertEqual(m["status_reason"], "interim: gates failed: GATE_CATEGORY_MINIMUMS", half)
            self.assertEqual(m["lint"]["sha256"], rc.file_sha256(os.path.join(REPO, half, "lint_report.json")), half)
            report = read_json(os.path.join(REPO, half, "lint_report.json"))
            self.assertEqual(report["failed_gates"], ["GATE_CATEGORY_MINIMUMS"], half)
            self.assertEqual(report["questions_sha256"], m["files"]["questions.json"], half)
            info = rb.load_qset_manifest(os.path.join(REPO, half, "questions.json"),
                                         os.path.join(REPO, half, "corpus.jsonl"))
            self.assertTrue(info["matches"], half)

    def test_the_public_half_commits_to_the_sealed_half_by_hash_and_nothing_else(self):
        public = read_json(os.path.join(REPO, self.PUBLIC, "manifest.json"))
        self.assertEqual(public["qset_version"], rc.CURRENT_QSET)
        self.assertEqual(public["split"]["half"], "public")
        self.assertEqual(set(public["split"]["sealed"]), {"questions_sha256", "note"})
        self.assertRegex(public["split"]["sealed"]["questions_sha256"], r"^[0-9a-f]{64}$")
        if self.sealed_held:
            self.assertEqual(public["split"]["sealed"]["questions_sha256"],
                             rc.file_sha256(os.path.join(REPO, self.SEALED, "questions.json")))

    def test_the_sealed_half_is_named_after_the_public_one(self):
        if not self.sealed_held:
            self.skipTest("the sealed half is not in this tree")
        public = read_json(os.path.join(REPO, self.PUBLIC, "manifest.json"))
        sealed = read_json(os.path.join(REPO, self.SEALED, "manifest.json"))
        self.assertEqual(public["qset_version"], rc.CURRENT_QSET)
        self.assertEqual(sealed["qset_version"], rc.CURRENT_QSET + rc.SEALED_SUFFIX)
        self.assertEqual(sealed["split"]["public"]["qset_version"], public["qset_version"])


def result_lines_in(path):
    """Every one-line result written out in a text file: a line that starts with the spec's name."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip().startswith(rc.SPEC_VERSION + " track=")]


class CommittedResultLineTests(unittest.TestCase):
    """Every one-line result this repository commits is a complete line by spec section 6,
    and every calibration number in the README is the number in the file it came from.

    The lines are the ones in the README and the docs, and the two in the reference.json of
    the current question set (and of its sealed half, in a tree that holds it). An older set
    kept in a development tree is a record of the harness that built it, and is not held to
    a later spec."""

    PUBLIC, SEALED = os.path.join("data", rc.CURRENT_QSET), os.path.join("sealed", rc.CURRENT_QSET + rc.SEALED_SUFFIX)

    def setUp(self):
        if not os.path.isfile(os.path.join(REPO, self.PUBLIC, "reference.json")):
            self.skipTest(f"{self.PUBLIC} not built")
        sealed_held = os.path.isfile(os.path.join(REPO, self.SEALED, "reference.json"))
        self.HALVES = (self.PUBLIC, self.SEALED) if sealed_held else (self.PUBLIC,)
        self.reference = read_json(os.path.join(REPO, self.PUBLIC, "reference.json"))
        with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
            self.readme = f.read()

    def table(self, header_starts):
        """The rows of the README table whose header line starts with header_starts, as lists of cells."""
        lines = self.readme.split("\n")
        start = next(i for i, line in enumerate(lines) if line.startswith(header_starts))
        rows = []
        for line in lines[start + 2:]:
            if not line.startswith("|"):
                break
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        return rows

    def test_every_line_in_the_readme_and_the_docs_is_complete(self):
        paths = [os.path.join(REPO, "README.md")] + sorted(glob.glob(os.path.join(REPO, "docs", "*.md")))
        found = {os.path.relpath(path, REPO): result_lines_in(path) for path in paths}
        self.assertEqual(len(found["README.md"]), 1)
        self.assertGreaterEqual(len(found[os.path.join("docs", "spec.md")]), 1)
        self.assertGreaterEqual(len(found[os.path.join("docs", "adapting.md")]), 2)
        for path, lines in found.items():
            for line in lines:
                self.assertEqual(rc.check_result_line(line), [], (path, line))

    def test_every_reference_line_is_complete_and_agrees_with_its_record_and_its_manifest(self):
        for half in self.HALVES:
            folder = os.path.join(REPO, half)
            reference, manifest = read_json(os.path.join(folder, "reference.json")), read_json(
                os.path.join(folder, "manifest.json"))
            questions = read_json(os.path.join(folder, "questions.json"))
            answerable = [q for q in questions if q["category"] != "abstention"]
            self.assertEqual(reference["qset_version"], manifest["qset_version"], half)
            self.assertEqual(sorted(reference["runs"]), ["bm25", "oracle"], half)
            floor = reference["runs"]["bm25"]["gold"]
            for name, run in reference["runs"].items():
                where = (half, name)
                line = run["result_line"]
                self.assertEqual(rc.check_result_line(line), [], where)
                f = rc.result_line_fields(line)
                k = f["k"]
                self.assertEqual(f["qset"], f"{manifest['qset_version']}@{manifest['files']['questions.json'][:8]}", where)
                self.assertEqual(f["writer"], rc.writer_label(manifest["model"]), where)
                self.assertEqual((f["track"], f["standard"]), ("none", "no"), where)
                self.assertEqual((f["verified"], run["verified"]), ("yes", "yes"), where)
                self.assertTrue(f["adapter"].startswith(name + "@"), where)
                # each figure on the line is the figure in the run's own record
                for kk, value in run["gold"].items():
                    self.assertEqual(f[f"gold@{kk}"], str(value), where + (kk,))
                self.assertEqual(f[f"skill@{k}"], str(run["skill"][k]), where)
                self.assertEqual(f[f"chance@{k}"], str(run["chance"][k]), where)
                self.assertEqual(f[f"hard@{k}"], str(run["hard"]["gold"][k]), where)
                self.assertEqual(f[f"mrr@{f['window']}"], str(run["mrr"]), where)
                self.assertEqual(f["version"], str(run["version_pct"]), where)
                # the floor on both lines is plain BM25's own gold at the headline k
                self.assertEqual(f[f"floor@{k}"], str(floor[k]), where)
                # the hard set and the categories are counted over this set's own questions
                self.assertEqual(run["hard"]["n"], sum(1 for q in answerable if q["category"] in rc.HARD_CATEGORIES),
                                 where)
                self.assertEqual({c: t["n"] for c, t in run["by_category"].items()},
                                 {c: sum(1 for q in answerable if q["category"] == c)
                                  for c in {q["category"] for q in answerable}}, where)
                self.assertRegex(run["records_hash"], r"^sha256:[0-9a-f]{64}$", where)
            oracle = reference["runs"]["oracle"]
            self.assertEqual(oracle["gold"][rc.result_line_fields(oracle["result_line"])["k"]], 100.0, half)
            self.assertEqual(oracle["hard"]["gold"][rc.result_line_fields(oracle["result_line"])["k"]], 100.0, half)

    def test_the_readme_line_and_the_adapting_guide_line_are_plain_bm25s_reference_line(self):
        line = self.reference["runs"]["bm25"]["result_line"]
        self.assertEqual(result_lines_in(os.path.join(REPO, "README.md")), [line])
        self.assertIn(line, result_lines_in(os.path.join(REPO, "docs", "adapting.md")))

    def test_the_calibration_table_is_the_reference_file(self):
        rows = {row[0]: row[1:] for row in self.table("| Adapter | gold@1 |")}
        self.assertEqual(sorted(rows), ["bm25", "oracle"])
        for name, cells in rows.items():
            run = self.reference["runs"][name]
            want = [run["gold"]["1"], run["gold"]["5"], run["gold"]["10"], run["gold"]["15"], run["skill"]["15"],
                    run["hard"]["gold"]["15"], round(run["mrr"], 3), run["version_pct"]]
            self.assertEqual([float(c) for c in cells], want, name)

    def test_the_hard_set_sentence_is_the_reference_file(self):
        bm25 = self.reference["runs"]["bm25"]
        hard_n = bm25["hard"]["n"]
        rest = [t for c, t in bm25["by_category"].items() if c not in rc.HARD_CATEGORIES]
        rest_n = sum(t["n"] for t in rest)
        rest_hits = sum(round(t["n"] * t["gold"]["15"] / 100.0) for t in rest)
        sentence = (f"plain BM25 scores {bm25['hard']['gold']['15']} on their {hard_n} questions and "
                    f"{round(100.0 * rest_hits / rest_n, 2)} on the other {rest_n}")
        self.assertIn(sentence, self.readme)
        self.assertIn(f"{hard_n} of v11's {hard_n + rest_n} answerable questions", self.readme)

    def test_the_overlap_table_is_the_lint_report_and_the_reference_file(self):
        overlap = read_json(os.path.join(REPO, self.PUBLIC, "lint_report.json"))["overlap"]
        by_category = self.reference["runs"]["bm25"]["by_category"]
        rows = self.table("| Category | Questions | Mean share")
        self.assertEqual(sorted(row[0] for row in rows), sorted(overlap["by_category"]))
        for category, questions, share, over, gold in rows:
            stats = overlap["by_category"][category]["content_words"]
            self.assertEqual(int(questions), stats["n"], category)
            self.assertEqual(share, f"{100.0 * stats['mean']:.1f}%", category)
            self.assertEqual(int(over), stats["over_mark"], category)
            self.assertEqual(float(gold), by_category[category]["gold"]["15"], category)
        shares = [float(row[2].rstrip("%")) for row in rows]
        self.assertEqual(shares, sorted(shares, reverse=True))  # the table runs from most shared to least
        whole = overlap["content_words"]
        self.assertEqual(overlap["mark"], 0.5)
        self.assertIn(f"the mean share is {round(100.0 * whole['mean'])}%, and {whole['over_mark']} of the "
                      f"{overlap['answerable']} answerable questions have more than half", self.readme)

    def test_the_first_interim_says_why(self):
        manifest = read_json(os.path.join(REPO, self.PUBLIC, "manifest.json"))
        report = read_json(os.path.join(REPO, self.PUBLIC, "lint_report.json"))
        self.assertEqual(manifest["lint"]["failed_gates"], ["GATE_CATEGORY_MINIMUMS"])
        line = next(line for line in self.readme.split("\n") if "interim" in line)
        self.assertIn("`GATE_CATEGORY_MINIMUMS`", line)
        counts = report["summary"]["category_counts"]
        short = {c: n for c, n in counts.items() if n < 25}
        self.assertEqual(sorted(short), ["correction_handling", "knowledge_update", "recency_preference"])
        for category, n in short.items():
            self.assertIn(f"{category} {n}", line)

    @unittest.skipUnless(os.environ.get("RECALL_SLOW_TESTS"),
                         "set RECALL_SLOW_TESTS=1 to run the oracle and plain BM25 on both v11 halves again "
                         "(about 5 minutes each)")
    def test_the_reference_runs_reproduce_each_committed_file(self):
        for half in self.HALVES:
            before = read_bytes(os.path.join(REPO, half, "reference.json"))
            result = rs.check_reference(os.path.join(REPO, half))
            self.assertEqual(result["differences"], [], half)
            self.assertEqual(result["notes"], [], half)  # on the machine that wrote it, the bytes agree too
            self.assertEqual(read_bytes(os.path.join(REPO, half, "reference.json")), before, half)


class ReferenceFreshSetTests(tg.GenTestCase):
    """relint_set.py's reference step on a set the generator just froze writes the generator's
    own bytes, and its check names what differs and writes nothing."""

    def fresh(self):
        res = self.gen(tg.toolboxes(24), "direct_recall_user=2,vocabulary_gap=2,abstention=1")
        self.assertTrue(res["check"]["ok"])
        return res["out"]

    def test_the_reference_step_matches_what_the_generator_wrote(self):
        out = self.fresh()
        files = SET_FILES + ("reference.json",)
        before = {name: read_bytes(os.path.join(out, name)) for name in files}
        result = rs.rerun_reference(out)
        self.assertEqual({name: read_bytes(os.path.join(out, name)) for name in files}, before)
        self.assertEqual(result["qset_version"], "set-a")
        self.assertEqual(sorted(result["lines"]), ["bm25", "oracle"])
        for line in result["lines"].values():
            self.assertEqual(rc.check_result_line(line), [], line)
        runs = read_json(os.path.join(out, "reference.json"))["runs"]
        self.assertEqual(runs["bm25"]["hard"]["n"], 2)  # the two vocabulary_gap questions
        self.assertEqual(set(runs["bm25"]["by_category"]), {"direct_recall_user", "vocabulary_gap"})
        os.remove(os.path.join(out, "reference.json"))
        rs.rerun_reference(out)
        self.assertEqual(read_bytes(os.path.join(out, "reference.json")), before["reference.json"])

    def test_the_check_names_what_differs_and_writes_nothing(self):
        out = self.fresh()
        r_path = os.path.join(out, "reference.json")
        clean = rs.check_reference(out)
        self.assertEqual((clean["differences"], clean["notes"]), ([], []))
        good = read_json(r_path)
        # a line from an older harness: no hard set on the line or in the record
        stale = json.loads(json.dumps(good))
        bm25 = stale["runs"]["bm25"]
        bm25["result_line"] = " ".join(p for p in bm25["result_line"].split() if not p.startswith("hard@"))
        del bm25["hard"]
        stale["runs"]["oracle"]["gold"]["1"] = 12.5
        stale["runs"]["extra"] = {}
        rs._dump(r_path, stale)
        written = read_bytes(r_path)
        found = rs.check_reference(out)["differences"]
        self.assertEqual(read_bytes(r_path), written)  # the check wrote nothing
        self.assertTrue(any(d.startswith("bm25: the result line differs") for d in found), found)
        self.assertIn("bm25: reference.json has no hard", found)
        self.assertIn("oracle: gold differs", found)
        self.assertIn("extra: reference.json holds a run the harness does not make", found)
        self.assertNotIn("oracle: records_hash differs", found)
        # scores that agree with a records_hash that does not: a note, not a difference
        other = json.loads(json.dumps(good))
        other["runs"]["bm25"]["records_hash"] = "sha256:" + "0" * 64
        rs._dump(r_path, other)
        result = rs.check_reference(out)
        self.assertEqual(result["differences"], [])
        self.assertEqual(len(result["notes"]), 1)
        self.assertIn("bm25: every figure agrees and records_hash differs", result["notes"][0])
        os.remove(r_path)
        with self.assertRaises(rs.RelintError):
            rs.check_reference(out)

    def test_the_reference_step_refuses_what_relint_refuses(self):
        out = self.fresh()
        m_path, r_path = os.path.join(out, "manifest.json"), os.path.join(out, "reference.json")
        before = read_bytes(r_path)
        m = read_json(m_path)
        rs._dump(m_path, dict(m, status="broken", status_reason="broken: the oracle did not score 100"))
        for step in (rs.rerun_reference, rs.check_reference):
            with self.assertRaises(rs.RelintError):
                step(out)
        rs._dump(m_path, m)
        q_path = os.path.join(out, "questions.json")
        questions = read_json(q_path)
        questions[0]["question"] = questions[0]["question"] + " (edited)"
        rs._dump(q_path, questions)
        for step in (rs.rerun_reference, rs.check_reference):
            with self.assertRaises(rs.RelintError):
                step(out)
            with self.assertRaises(rs.RelintError):
                step(self.tmp)  # not a set at all
        self.assertEqual(read_bytes(r_path), before)

    def test_cli(self):
        out = self.fresh()
        r_path = os.path.join(out, "reference.json")
        before = read_bytes(r_path)

        def run(*argv):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = rs.main_reference(list(argv))
            return code, stdout.getvalue(), stderr.getvalue()

        code, text, _ = run(out)
        self.assertEqual(code, 0)
        self.assertIn("set-a, reference.json rewritten", text)
        self.assertEqual(len(re.findall(r"^  recall/1\.0 track=none ", text, re.M)), 2)
        self.assertEqual(read_bytes(r_path), before)
        code, text, _ = run("--check", out)
        self.assertEqual(code, 0)
        self.assertIn("set-a, reference.json is what the runs give", text)
        tampered = read_json(r_path)
        tampered["runs"]["bm25"]["mrr"] = 0.0
        rs._dump(r_path, tampered)
        code, text, _ = run("--check", out)
        self.assertEqual(code, 1)
        self.assertIn("set-a, reference.json is NOT what the runs give", text)
        self.assertIn("DIFFERS bm25: mrr differs", text)
        code, _, err = run("--check", os.path.join(self.tmp, "nowhere"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR:", err)


class RelintFreshSetTests(tg.GenTestCase):
    """relint_set.py on a set the generator just froze writes the generator's own bytes, and
    refuses what it must not touch."""

    def fresh(self):
        res = self.gen(tg.toolboxes(24), "direct_recall_user=2,vocabulary_gap=2,abstention=1")
        self.assertTrue(res["check"]["ok"])
        return res["out"]

    def test_relint_matches_what_the_generator_wrote(self):
        out = self.fresh()
        before = {name: read_bytes(os.path.join(out, name)) for name in SET_FILES}
        result = rs.relint(out)
        after = {name: read_bytes(os.path.join(out, name)) for name in SET_FILES}
        self.assertEqual(after, before)
        self.assertEqual(result["qset_version"], "set-a")
        self.assertEqual(result["status"], "interim")
        self.assertIn("GATE_VERSIONS_MATCH", result["failed_gates"])  # a set that is not current keeps failing it

    def test_relint_rewrites_the_lint_block_and_status_from_a_fresh_lint(self):
        out = self.fresh()
        m_path = os.path.join(out, "manifest.json")
        m = read_json(m_path)
        m["status"], m["standard_eligible"], m["status_reason"] = "standard", True, "stale"
        m["lint"] = {"report": "lint_report.json", "sha256": "stale", "gates": []}
        rs._dump(m_path, m)
        os.remove(os.path.join(out, "lint_report.json"))
        rs.relint(out)
        fresh = read_json(m_path)
        self.assertEqual((fresh["status"], fresh["standard_eligible"]), ("interim", False))
        self.assertTrue(fresh["status_reason"].startswith("interim: gates failed: "))
        self.assertEqual(fresh["lint"]["sha256"], rc.file_sha256(os.path.join(out, "lint_report.json")))
        self.assertEqual(list(fresh), list(m))  # every other field stays where it was

    def test_relint_refuses_a_broken_set_and_files_the_manifest_does_not_describe(self):
        out = self.fresh()
        m_path = os.path.join(out, "manifest.json")
        m = read_json(m_path)
        broken = dict(m, status="broken", status_reason="broken: the oracle did not score 100 on the gold tier")
        rs._dump(m_path, broken)
        with self.assertRaises(rs.RelintError):
            rs.relint(out)
        rs._dump(m_path, m)
        q_path = os.path.join(out, "questions.json")
        questions = read_json(q_path)
        questions[0]["question"] = questions[0]["question"] + " (edited)"
        rs._dump(q_path, questions)
        with self.assertRaises(rs.RelintError):
            rs.relint(out)
        with self.assertRaises(rs.RelintError):
            rs.relint(self.tmp)  # not a set at all

    def test_cli(self):
        out = self.fresh()
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(rs.main([out]), 0)
            self.assertEqual(rs.main([os.path.join(self.tmp, "nowhere")]), 2)
        self.assertIn("set-a is interim", stdout.getvalue())
        self.assertIn("GATE_VERSIONS_MATCH", stdout.getvalue())
        self.assertIn("ERROR:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
