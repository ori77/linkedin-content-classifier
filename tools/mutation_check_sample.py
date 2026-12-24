"""Mutation check for src/lisc_classifier/sample.py (Step 21).
Run:  python tools/mutation_check_sample.py        (exit 0 = all killed)
"""
import sys

from mutation_runner import run_mutations

MUTATIONS = [
    ("files: one file not copied", '"sample_assignments.csv", "sample_results.jsonl")', '"sample_assignments.csv")'),
    ("copy: existing files overwritten", "    if existing:\n", "    if False:\n"),
    ("copy: overwrite not reported", "{', '.join(existing)}; choose another folder or remove them", "x"),
    ("copy: folder not created", "out.mkdir(parents=True, exist_ok=True)", "pass"),
    ("copy: files not copied", "shutil.copyfile(path, out / name)", "pass"),
    ("main: overwrite exits 0", "        print(f\"ERROR: {exc}\", file=sys.stderr)\n        return 2", "        print(f\"ERROR: {exc}\", file=sys.stderr)\n        return 0"),
    ("main: default folder changed", 'default="sample"', 'default="samples"'),
    ("main: load command not shown", "  lisc load --jsonl", "  lisc loadx --jsonl"),
    ("main: dashboard command not shown", "  lisc dashboard --db", "  lisc board --db"),
    ("main: classify command not shown", "  lisc classify --csv", "  lisc run --csv"),
]

if __name__ == "__main__":
    sys.exit(run_mutations("src/lisc_classifier/sample.py", "tests/test_end_to_end.py", MUTATIONS))
