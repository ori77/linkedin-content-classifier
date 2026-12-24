"""End to end (Step 21): the `lisc` command from sample files to exports, with a scripted stand-in for Ollama.

No real model and none of the user's data is involved: the posts are the invented ones shipped with the package.
"""
import json
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lisc_classifier import cli, dashboard_data as D, sample

SUMMARY = " ".join(["word"] * 60)
ANSWER_A = {"evidence": "chunking", "subtopic_id": "rag.chunking"}
ANSWER_B = {"key_points": ["a point"], "stated_size": "", "stated_count": 0, "stated_unit": "none", "basis": "post_only",
            "content_type": "tutorial", "content_type_reason": "r", "difficulty": "intermediate", "difficulty_reason": "r",
            "cover_minutes": 2, "understand_minutes": 10, "time_reason": "r",
            "alignment": {"applicability": 8, "technical_depth": 6, "hands_on": 9, "currency": 7, "career_value": 5,
                          "production_relevance": 4},
            "alignment_reason": "r", "summary": SUMMARY, "self_confidence": 0.8}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        answer = ANSWER_A if "evidence" in payload["format"]["properties"] else ANSWER_B
        body = json.dumps({"message": {"content": json.dumps(answer)}, "done_reason": "stop",
                           "prompt_eval_count": 50, "eval_count": 10}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "s"
    assert cli.main(["sample", "--out-dir", str(d)]) == 0
    return d


def paths(d):
    return {"csv": str(d / "sample_posts.csv"), "tax": str(d / "sample_taxonomy.yaml"),
            "assign": str(d / "sample_assignments.csv"), "jsonl": str(d / "sample_results.jsonl")}


def test_sample_copies_four_files_and_never_overwrites(tmp_path, capsys):
    d = tmp_path / "x"
    assert cli.main(["sample", "--out-dir", str(d)]) == 0
    assert sorted(p.name for p in d.iterdir()) == sorted(sample.FILES)
    out = capsys.readouterr().out
    assert "lisc load --jsonl" in out and "lisc dashboard --db" in out and "lisc classify --csv" in out
    assert cli.main(["sample", "--out-dir", str(d)]) == 2
    err = capsys.readouterr().err
    assert "already has sample_posts.csv" in err and "choose another folder" in err


def test_the_default_folder_is_called_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["sample"]) == 0 and (tmp_path / "sample" / "sample_posts.csv").exists()


def test_the_sample_posts_are_invented_and_linked(folder):
    import csv
    rows = list(csv.DictReader((folder / "sample_posts.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 10 and all(r["author"].startswith("Sample Author") for r in rows)
    assert all(r["post_url"].startswith("https://www.linkedin.com/feed/update/urn:li:activity:") for r in rows)
    assert sum(1 for r in rows if not r["text"]) == 1                      # one post without text


def test_the_ready_made_results_load_cleanly(folder, tmp_path, capsys):
    p, db = paths(folder), tmp_path / "lib.sqlite"
    assert cli.main(["load", "--jsonl", p["jsonl"], "--csv", p["csv"], "--taxonomy", p["tax"], "--db", str(db)]) == 0
    assert "checks passed" in capsys.readouterr().out
    with closing(D.connect(db)) as con:
        rows = D.load_library(con)
    assert len(rows) == 9 and all(r["post_url"] for r in rows)
    assert {r["model"] for r in rows} == {"sample-fake-model"}             # honest: not a real model
    assert sum(1 for r in rows if r["model_flagged"]) == 2          # the review rule applied now (3 when the run was written)


def test_classify_load_export_with_a_scripted_model(folder, server, tmp_path, capsys):
    p, db, out = paths(folder), tmp_path / "lib.sqlite", tmp_path / "mine.jsonl"
    assert cli.main(["classify", "--csv", p["csv"], "--taxonomy", p["tax"], "--assignments", p["assign"],
                     "--model", "scripted", "--url", server, "--out", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 9          # 10 posts, one without text
    assert cli.main(["load", "--jsonl", str(out), "--csv", p["csv"], "--taxonomy", p["tax"], "--db", str(db)]) == 0
    exports = tmp_path / "exports"
    assert cli.main(["export", "--db", str(db), "--out-dir", str(exports)]) == 0
    assert (exports / "library.csv").exists() and (exports / "library.json").exists()
    data = json.loads((exports / "library.json").read_text(encoding="utf-8"))
    assert data["count"] == 9 and all(r["post_url"] for r in data["rows"])  # every row links back to its post
    assert "9 posts in the library" in capsys.readouterr().out


def test_dashboard_data_reads_the_sample_database(folder, tmp_path):
    p, db = paths(folder), tmp_path / "lib.sqlite"
    assert cli.main(["load", "--jsonl", p["jsonl"], "--csv", p["csv"], "--taxonomy", p["tax"], "--db", str(db)]) == 0
    with closing(D.connect(db)) as con:
        rows = D.load_library(con)
    assert {r["subtopic_id"] for r in rows} >= {"rag.chunking", "agents.multi-agent", "other.general"}
