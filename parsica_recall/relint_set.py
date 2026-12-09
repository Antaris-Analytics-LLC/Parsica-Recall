#!/usr/bin/env python3
"""
The two release steps that bring a frozen question set's derived files up to the harness
that ships with it (docs/generation.md section 9). Neither touches a question, a record or
the generation record.

    parsica-recall relint data/v11 sealed/v11-sealed
    parsica-recall reference data/v11 sealed/v11-sealed
    parsica-recall reference --check data/v11

relint lints questions.json against corpus.jsonl with the lint spec and the README, exactly
as the generator did when it froze the set, and rewrites lint_report.json and the manifest's
lint block and status. Nothing else in the folder changes: not the questions, not the
corpus, not the reference runs, not the generation record, and no other field of the
manifest. The one gate whose result depends on the harness rather than on the set is
GATE_VERSIONS_MATCH, which compares the set's version with recall_common.CURRENT_QSET; that
is why making a set current re-runs the lint in the same pull request.

reference runs the oracle and plain BM25 on the set, twice each, exactly as the generator
did when it froze the set, and rewrites reference.json. Nothing else in the folder changes.
A release that changes the one-line result runs it, so that the lines a set ships with are
lines the shipped harness writes (spec section 6); the scores do not move unless the scorer
did. It takes about five minutes for a set over 10,000 records.

reference --check makes the same four runs and writes nothing. It compares what they give
with the reference.json that is there, field by field, and lists every difference: the way
to check a set's committed calibration numbers on your own machine, and the check the
continuous integration runs on every change.

Exit status: 0 when every folder was rewritten (with --check: when every folder's
reference.json is what the runs give), 1 when --check found a difference, 2 when a folder
could not be read, or is marked broken (a set the oracle check failed is not released; fix
it first).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import lint_validator as lv
from . import recall_common as rc

REPO_DIR = rc.ROOT_DIR  # the repository's root in a checkout, the package folder in an installed copy
DEFAULT_README = os.path.join(REPO_DIR, "README.md")


class RelintError(Exception):
    """A folder that is not a frozen set, or one that must not be relinted."""


def _dump(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF on every operating system, as the generator writes
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def lint_block(report: Dict[str, Any], lint_path: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """The manifest's lint block, in the shape generate_questions.py writes it."""
    return {"report": "lint_report.json", "sha256": rc.file_sha256(lint_path),
            "spec_version": spec.get("spec_version"),
            "items_with_errors": report["summary"]["items_with_errors"],
            "gates_passed": report["gates_passed"], "failed_gates": report["failed_gates"],
            "gates": [{"id": g["id"], "passed": g["passed"], "applicable": g["applicable"]} for g in report["gates"]]}


def status_fields(report: Dict[str, Any], store_ids: bool) -> Dict[str, Any]:
    """status, standard_eligible and status_reason, by the generator's rule: a private set
    (store ids) or any failed gate makes a set interim; otherwise it is standard."""
    reasons: List[str] = []
    if store_ids:
        reasons.append("store ids (private set)")
    if not report["gates_passed"]:
        reasons.append("gates failed: " + ", ".join(report["failed_gates"]))
    return {"status": "interim" if reasons else "standard",
            "standard_eligible": not reasons,
            "status_reason": ("interim: " + "; ".join(reasons)) if reasons else "standard: every gate passes"}


def relint(folder: str, spec_path: str = lv.DEFAULT_SPEC, readme_path: Optional[str] = DEFAULT_README) -> Dict[str, Any]:
    """Re-lint the set in folder and rewrite its lint_report.json and manifest.json.
    Returns the set's name, its status and the gates that failed."""
    q_path = os.path.join(folder, "questions.json")
    c_path = os.path.join(folder, "corpus.jsonl")
    m_path = os.path.join(folder, "manifest.json")
    lint_path = os.path.join(folder, "lint_report.json")
    for path in (q_path, c_path, m_path):
        if not os.path.isfile(path):
            raise RelintError(f"{folder} is not a frozen set: {os.path.basename(path)} is missing")
    with open(m_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("status") == "broken":
        raise RelintError(f"{folder} is marked broken ({manifest.get('status_reason')}); a broken set is not released")
    version = manifest.get("qset_version")
    if not version:
        raise RelintError(f"{folder}: manifest.json has no qset_version")
    files = manifest.get("files") or {}
    if files.get("questions.json") != rc.file_sha256(q_path) or files.get("corpus.jsonl") != rc.file_sha256(c_path):
        raise RelintError(f"{folder}: manifest.json does not describe these questions.json and corpus.jsonl")
    store_ids = manifest.get("id_scheme") == "store"
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    with open(q_path, encoding="utf-8") as f:
        questions = json.load(f)
    records = lv.load_jsonl(c_path)
    readme = None
    if readme_path and os.path.exists(readme_path):
        with open(readme_path, encoding="utf-8") as f:
            readme = f.read()

    report = lv.lint(questions, records, spec, readme_text=readme, qset_version=version, store_ids=store_ids)
    report["questions_file"] = "questions.json"
    report["questions_sha256"] = files["questions.json"]
    report["corpus_file"] = "corpus.jsonl"
    report["corpus_sha256"] = files["corpus.jsonl"]
    _dump(lint_path, report)

    manifest.update(status_fields(report, store_ids))
    manifest["lint"] = lint_block(report, lint_path, spec)
    _dump(m_path, manifest)
    return {"folder": folder, "qset_version": version, "status": manifest["status"],
            "failed_gates": report["failed_gates"], "items_with_errors": report["summary"]["items_with_errors"]}


def _reference_runs(folder: str, refused: str) -> Tuple[str, Dict[str, Any]]:
    """The frozen set in folder: its name, and the oracle and plain BM25 run on it now, twice
    each, in the shape reference.json holds them. A set the oracle no longer scores 100 on is
    refused; refused finishes that sentence."""
    from . import generate_questions as gq  # here, not at the top: the lint needs none of the builder

    q_path = os.path.join(folder, "questions.json")
    c_path = os.path.join(folder, "corpus.jsonl")
    m_path = os.path.join(folder, "manifest.json")
    for path in (q_path, c_path, m_path):
        if not os.path.isfile(path):
            raise RelintError(f"{folder} is not a frozen set: {os.path.basename(path)} is missing")
    with open(m_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("status") == "broken":
        raise RelintError(f"{folder} is marked broken ({manifest.get('status_reason')}); a broken set is not released")
    version = manifest.get("qset_version")
    if not version:
        raise RelintError(f"{folder}: manifest.json has no qset_version")
    files = manifest.get("files") or {}
    if files.get("questions.json") != rc.file_sha256(q_path) or files.get("corpus.jsonl") != rc.file_sha256(c_path):
        raise RelintError(f"{folder}: manifest.json does not describe these questions.json and corpus.jsonl")
    check = gq.oracle_check(q_path, c_path, manifest.get("id_scheme") == "store")
    if not check["ok"]:
        missed = ", ".join(f"{m['id']} ({m['reason']})" for m in check["missed"][:5])
        raise RelintError(f"{folder}: the oracle does not score 100 on the gold tier (missed {missed}), so {refused}")
    return version, check["reference"]


def rerun_reference(folder: str) -> Dict[str, Any]:
    """Run the oracle and plain BM25 on the frozen set in folder and rewrite its
    reference.json, in the generator's own shape and bytes. Returns the set's name and the
    two result lines. A set the oracle no longer scores 100 on is refused, and its
    reference.json is left as it was."""
    from . import generate_questions as gq

    version, runs = _reference_runs(folder, "reference.json was left as it was")
    gq._dump(os.path.join(folder, "reference.json"), {"qset_version": version, "runs": runs})
    return {"folder": folder, "qset_version": version,
            "lines": {name: run["result_line"] for name, run in runs.items()}}


def check_reference(folder: str) -> Dict[str, Any]:
    """Run the oracle and plain BM25 on the frozen set in folder and compare what they give
    with its reference.json. Nothing is written. Returns the set's name, the two result
    lines, every difference (one sentence each; none means the file is what the runs give)
    and any notes.

    Every field of each run is compared as it is, except records_hash. That one is a hash
    of every returned score at full precision, and the last digit of a BM25 score can
    differ between two machines' math libraries without moving a rank or a figure. So when
    a run's scores all agree and only its records_hash differs, that is a note, not a
    difference."""
    version, runs = _reference_runs(folder, "there is nothing to compare")
    runs = json.loads(json.dumps(runs))  # as a reader of the file sees them
    r_path = os.path.join(folder, "reference.json")
    if not os.path.isfile(r_path):
        raise RelintError(f"{folder} has no reference.json to check")
    with open(r_path, encoding="utf-8") as f:
        committed = json.load(f)
    differences: List[str] = []
    notes: List[str] = []
    if committed.get("qset_version") != version:
        differences.append(f"reference.json says qset_version {committed.get('qset_version')!r}; "
                           f"the manifest says {version!r}")
    have_runs = committed.get("runs") or {}
    for name in sorted(set(have_runs) - set(runs)):
        differences.append(f"{name}: reference.json holds a run the harness does not make")
    for name, fresh in runs.items():
        have = have_runs.get(name)
        if not isinstance(have, dict):
            differences.append(f"{name}: reference.json has no such run")
            continue
        before = len(differences)
        if have.get("result_line") != fresh["result_line"]:
            differences.append(f"{name}: the result line differs\n      reference.json: {have.get('result_line')}"
                               f"\n      this run:       {fresh['result_line']}")
        for key in sorted((set(have) | set(fresh)) - {"result_line", "records_hash"}):
            if key not in have:
                differences.append(f"{name}: reference.json has no {key}")
            elif key not in fresh:
                differences.append(f"{name}: reference.json holds {key}, which the harness does not write")
            elif have[key] != fresh[key]:
                differences.append(f"{name}: {key} differs")
        if have.get("records_hash") != fresh["records_hash"]:
            if len(differences) == before:
                notes.append(f"{name}: every figure agrees and records_hash differs "
                             f"({have.get('records_hash')} in reference.json, {fresh['records_hash']} here), so a "
                             "returned score differs past the digits any figure shows")
            else:
                differences.append(f"{name}: records_hash differs")
    return {"folder": folder, "qset_version": version, "differences": differences, "notes": notes,
            "lines": {name: run["result_line"] for name, run in runs.items()}}


def main_reference(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run the oracle and plain BM25 on frozen question sets again and "
                                            "rewrite their reference.json (the release step when the one-line "
                                            "result changes), or with --check compare and write nothing")
    p.add_argument("folders", nargs="+", help="Question-set folders, such as data/v11 sealed/v11-sealed")
    p.add_argument("--check", action="store_true",
                   help="Write nothing: compare what the runs give with each folder's reference.json and list "
                        "every difference (exit 1 when there is one)")
    args = p.parse_args(argv)
    differ = False
    for folder in args.folders:
        try:
            result = check_reference(folder) if args.check else rerun_reference(folder)
        except (OSError, ValueError, RelintError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if not args.check:
            print(f"{result['folder']}: {result['qset_version']}, reference.json rewritten")
        elif result["differences"]:
            differ = True
            print(f"{result['folder']}: {result['qset_version']}, reference.json is NOT what the runs give")
            for d in result["differences"]:
                print(f"  DIFFERS {d}")
        else:
            print(f"{result['folder']}: {result['qset_version']}, reference.json is what the runs give")
        for note in result.get("notes", []):
            print(f"  note: {note}")
        for line in result["lines"].values():
            print(f"  {line}")
    return 1 if differ else 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Re-lint frozen question sets in place and rewrite their lint report "
                                            "and manifest status (the release step)")
    p.add_argument("folders", nargs="+", help="Question-set folders, such as data/v11 sealed/v11-sealed")
    p.add_argument("--spec", default=lv.DEFAULT_SPEC, help="Lint spec JSON")
    p.add_argument("--readme", default=DEFAULT_README, help="README checked by GATE_VERSIONS_MATCH")
    args = p.parse_args(argv)
    try:
        results = [relint(folder, args.spec, args.readme) for folder in args.folders]
    except (OSError, ValueError, RelintError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for r in results:
        failed = ", ".join(r["failed_gates"]) or "none"
        print(f"{r['folder']}: {r['qset_version']} is {r['status']}; items with errors {r['items_with_errors']}; "
              f"gates failed: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
