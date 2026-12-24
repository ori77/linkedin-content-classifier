# LinkedIn Saved Classifier

[![tests](https://github.com/ori77/linkedin-content-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/ori77/linkedin-content-classifier/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

Turn your pile of saved LinkedIn posts into an organised, searchable library, **using a local model on your own computer**. Nothing is sent to a cloud service: the model runs in [Ollama](https://ollama.com), and the database stays in a file on your disk.

Every post gets seven labels:

| # | Label | Values |
|---|---|---|
| 1 | Topic | from your own taxonomy (the tool can draft one from your posts) |
| 2 | Subtopic | from the same taxonomy |
| 3 | Difficulty | beginner, intermediate, advanced, expert |
| 4 | Time | minutes to *cover* it and to *understand* it (computed by code from rules, not guessed by the model) |
| 5 | Content type | tutorial, mini-project, full project, interview question set, news, miscellaneous |
| 6 | AI-engineer alignment | a score from 0 to 10, built from six sub-scores |
| 7 | Summary | one paragraph: what the post says and why it was written |

Every result links back to its source post. A review screen lists the posts the tool is unsure about, and your fixes are stored.

## Try it in two minutes (no model needed)

```bash
pip install "linkedin-saved-classifier[dashboard] @ git+https://github.com/ori77/linkedin-content-classifier.git"

lisc sample                       # copies 10 invented posts and ready-made results into ./sample
lisc load --jsonl sample/sample_results.jsonl --csv sample/sample_posts.csv \
          --taxonomy sample/sample_taxonomy.yaml --db sample/library.sqlite
lisc dashboard --db sample/library.sqlite
lisc export --db sample/library.sqlite --out-dir sample/exports
```

> **Read this about the sample.** The posts are invented. `sample_results.jsonl` was made by the real classifier talking to a *scripted stand-in* for the model (its model name is `sample-fake-model`). It shows what the output looks like. It says nothing about how good a real model is.

## Classify with a real model

You need [Ollama](https://ollama.com) running and a model pulled, for example `ollama pull gemma4:e4b`.

```bash
lisc check-ollama                                   # does Ollama answer?
lisc sample --out-dir sample
lisc classify --csv sample/sample_posts.csv --taxonomy sample/sample_taxonomy.yaml \
              --assignments sample/sample_assignments.csv --model gemma4:e4b --out sample/my_results.jsonl
```

A stopped run resumes where it stopped, and finished posts are never classified twice.

## Use it on your own saved posts

This is the workflow the tool was built and tested with (about 670 posts). It is hands-on and slow: expect hours of model time and some manual editing of the draft taxonomy.

| Step | Command | What it does |
|---|---|---|
| 1 | `lisc ingest-parse` | reads saved-page HTML files you captured in your browser into one CSV |
| 2 | `lisc ingest-merge` | joins that CSV with the "Saved Items" file from LinkedIn's data export (adds the save date) |
| 3 | `lisc keyphrases`, `lisc embeddings`, `lisc cluster` | find the groups in your posts |
| 4 | `lisc taxonomy-draft`, then edit the draft by hand, then `lisc taxonomy-freeze` | produce your taxonomy and the clustering's opinion of each post |
| 5 | `lisc classify` | label every post |
| 6 | `lisc load`, `lisc dashboard`, `lisc export` | database, dashboard and CSV / JSON files |

Run `lisc <command> --help` for the options of each step. The discovery steps (3 and 4) need `pip install "linkedin-saved-classifier[ingest,discover,dashboard]"`.

The tool never fetches a link, never opens LinkedIn and never logs in: it only reads files you give it.

## Privacy

- Everything runs locally: the model, the database and the exports.
- Your posts, the database, the results files and the exports contain text and links from your account. **Keep them out of git.** This repository's `.gitignore` already excludes them.
- The dashboard runs on your computer. Do not use Streamlit's "Deploy" button or publish the page: it shows your saved posts.
- Only the invented sample data is in this repository.

## How good is it? (measured, with caveats)

Measured on a hand-labelled set of **30 of the author's own posts** with `gemma4:e4b`:

| Label | Result |
|---|---|
| Topic | 17 of 30 (57%) |
| Subtopic | 13 of 30 (43%) |
| Difficulty, within one level | 30 of 30 (exact: 17 of 30) |
| Content type | 26 of 29 (90%) |

Time, alignment score and summary were **not** measured against labels. Thirty posts is a small set, and some rules were tuned after looking at these same posts, so the real numbers are probably lower. Seven of the 30 posts were wrong in every run, which points at overlapping subtopics in the taxonomy rather than at the model. The review screen exists because of this: it lists the posts the tool is least sure about.

## Limits

- Built and tested on the author's machine (Windows, Python 3.11, 6 GB GPU, Ollama). Linux and macOS run the test suite in CI, but the full workflow was not tried there.
- The ingest step reads LinkedIn's page layout as of late 2026. If LinkedIn changes it, the parser may need updating.
- The labels are model output. Treat them as a first sort, not as facts.

## Development

```bash
git clone https://github.com/ori77/linkedin-content-classifier.git
cd linkedin-content-classifier
pip install -e ".[dev,dashboard,ingest,discover]"
python -m pytest -q
```

`tools/` holds mutation checks: scripts that break the code on purpose and confirm the tests notice. Run one with `python tools/mutation_check_scoring.py`.

The original product design is kept in [docs/product-vision.md](docs/product-vision.md), [HLD.md](HLD.md) and [LLD.md](LLD.md). It describes a larger target than what is built, so read it as a plan.

## License

MIT, see [LICENSE](LICENSE).
