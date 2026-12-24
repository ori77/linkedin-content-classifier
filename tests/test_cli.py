"""Tests for src/lisc_classifier/cli.py, __main__.py and dashboard_launch.py (Step 20): the `lisc` command."""
import subprocess
import sys

import pytest

from lisc_classifier import cli, dashboard_launch

NAMES = ["ingest-parse", "ingest-merge", "keyphrases", "embeddings", "cluster", "taxonomy-draft",
         "taxonomy-freeze", "classify", "load", "dashboard", "export", "sample", "check-ollama"]


def test_the_command_list_is_complete():
    assert list(cli.COMMANDS) == NAMES


def test_every_command_points_at_a_real_function():
    from importlib import import_module
    for name, (module, func, text) in cli.COMMANDS.items():
        assert callable(getattr(import_module(module), func)), name
        assert text.strip(), name


def test_no_command_prints_the_list_and_exits_0(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in NAMES)
    assert all(text in out for _, _, text in cli.COMMANDS.values())


def test_help_flags_print_the_list(capsys):
    assert cli.main(["--help"]) == 0 and cli.main(["-h"]) == 0
    assert "usage: lisc" in capsys.readouterr().out


def test_unknown_command_exits_2_and_names_it(capsys):
    assert cli.main(["bogus"]) == 2
    err = capsys.readouterr().err
    assert "unknown command 'bogus'" in err and "check-ollama" in err


def test_the_rest_of_the_line_is_passed_on(monkeypatch):
    seen = {}
    monkeypatch.setitem(cli.COMMANDS, "export", ("lisc_classifier.export", "main", "x"))
    import lisc_classifier.export as E
    monkeypatch.setattr(E, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert cli.main(["export", "--format", "csv"]) == 0
    assert seen["argv"] == ["--format", "csv"]


def test_the_exit_code_of_the_tool_is_returned(monkeypatch):
    import lisc_classifier.export as E
    monkeypatch.setattr(E, "main", lambda argv: 3)
    assert cli.main(["export"]) == 3


def test_a_tool_returning_nothing_means_success(monkeypatch):
    import lisc_classifier.export as E
    monkeypatch.setattr(E, "main", lambda argv: None)
    assert cli.main(["export"]) == 0


@pytest.mark.parametrize("name", [n for n in NAMES if n != "dashboard" and not n.startswith("ingest")])
def test_each_tool_answers_help(name):
    r = subprocess.run([sys.executable, "-m", "lisc_classifier", name, "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "usage" in r.stdout.lower()


@pytest.mark.parametrize("name", ["ingest-parse", "ingest-merge"])
def test_ingest_tools_without_arguments_explain_and_exit_2(name):
    r = subprocess.run([sys.executable, "-m", "lisc_classifier", name], capture_output=True, text=True)
    assert r.returncode == 2 and "Usage" in r.stdout


def test_dashboard_command_line(monkeypatch):
    cmd = dashboard_launch.command(["--db", "x.sqlite"])
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("dashboard_app.py")
    assert "--browser.gatherUsageStats=false" in cmd
    assert cmd[-3:] == ["--", "--db", "x.sqlite"]


def test_dashboard_starts_streamlit(monkeypatch):
    calls = []
    monkeypatch.setattr(dashboard_launch.subprocess, "call", lambda c: calls.append(c) or 5)
    assert dashboard_launch.main(["--db", "y"]) == 5
    assert calls and calls[0][-2:] == ["--db", "y"]


def test_dashboard_without_streamlit_explains_and_exits_1(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "streamlit", None)      # makes `import streamlit` fail
    called = []
    monkeypatch.setattr(dashboard_launch.subprocess, "call", lambda c: called.append(c))
    assert dashboard_launch.main([]) == 1 and not called
    assert "pip install" in capsys.readouterr().err
