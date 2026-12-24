"""`lisc sample`: copy the invented sample files so you can try the tool in two minutes.

The posts are made up. The results file was produced by the real classifier talking to a scripted
stand-in for the model (model name "sample-fake-model"), so the labels show what the output looks
like, not how good a real model is.
"""
import argparse
import shutil
import sys
from importlib import resources
from pathlib import Path

FILES = ("sample_posts.csv", "sample_taxonomy.yaml", "sample_assignments.csv", "sample_results.jsonl")


def copy_samples(out_dir) -> list[Path]:
    """Copy the sample files into out_dir (made if needed). Refuses to overwrite anything."""
    out = Path(out_dir)
    existing = [f for f in FILES if (out / f).exists()]
    if existing:
        raise FileExistsError(f"{out} already has {', '.join(existing)}; choose another folder or remove them")
    out.mkdir(parents=True, exist_ok=True)
    src = resources.files("lisc_classifier") / "data" / "sample"
    written = []
    for name in FILES:
        with resources.as_file(src / name) as path:
            shutil.copyfile(path, out / name)
        written.append(out / name)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Copy the invented sample files (10 posts, a small taxonomy, ready-made results).")
    parser.add_argument("--out-dir", default="sample", help="folder to copy them into (default: sample)")
    args = parser.parse_args(argv)
    try:
        files = copy_samples(args.out_dir)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    d = args.out_dir
    print(f"Copied {len(files)} files into {d}\n")
    print("Look at the results without any model:")
    print(f"  lisc load --jsonl {d}/sample_results.jsonl --csv {d}/sample_posts.csv --taxonomy {d}/sample_taxonomy.yaml --db {d}/library.sqlite")
    print(f"  lisc dashboard --db {d}/library.sqlite\n")
    print("Or classify the sample posts with your own Ollama model:")
    print(f"  lisc classify --csv {d}/sample_posts.csv --taxonomy {d}/sample_taxonomy.yaml --assignments {d}/sample_assignments.csv --model <your model> --out {d}/my_results.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
