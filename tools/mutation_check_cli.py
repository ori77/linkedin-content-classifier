"""Mutation check for src/lisc_classifier/cli.py and dashboard_launch.py (Step 20).
Run:  python tools/mutation_check_cli.py        (exit 0 = all killed)
"""
import sys

from mutation_runner import run_mutations

CLI = [
    ("help: exit code not 0", "        print(_usage())\n        return 0", "        print(_usage())\n        return 1"),
    ("help: -h not accepted", 'argv[0] in ("-h", "--help")', 'argv[0] in ("--help",)'),
    ("empty line: not handled", "if not argv or argv[0]", "if argv and argv[0]"),
    ("unknown: exit code not 2", "        return 2\n    module_name", "        return 0\n    module_name"),
    ("unknown: list not shown", "unknown command '{name}'\\n\\n{_usage()}", "unknown command '{name}'"),
    ("unknown: printed to stdout", "{_usage()}\", file=sys.stderr)", "{_usage()}\")"),
    ("args: first word passed on", "func(rest)", "func(argv)"),
    ("exit: tool's code dropped", "return func(rest) or 0", "func(rest)\n    return 0"),
    ("exit: None not success", "return func(rest) or 0", "return func(rest)"),
    ("usage: a command missing", '    "export": ("lisc_classifier.export", "main", "write CSV / JSON files"),\n', ""),
    ("usage: command shows no help text", "{name:<16} {text}", "{name:<16}"),
]
LAUNCH = [
    ("command: usage statistics on", '"--browser.gatherUsageStats=false", ', ""),
    ("command: separator missing", '"--", *argv', "*argv"),
    ("command: arguments dropped", '"--", *argv]', '"--"]'),
    ("command: wrong app", 'APP = Path(__file__).resolve().parent / "dashboard_app.py"', 'APP = Path(__file__).resolve().parent / "dashboard.py"'),
    ("main: exit code lost", "return subprocess.call(command(argv))", "subprocess.call(command(argv))\n    return 0"),
    ("main: missing Streamlit not reported", "    except ImportError:", "    except ZeroDivisionError:"),
]

if __name__ == "__main__":
    a = run_mutations("src/lisc_classifier/cli.py", "tests/test_cli.py", CLI)
    b = run_mutations("src/lisc_classifier/dashboard_launch.py", "tests/test_cli.py", LAUNCH)
    sys.exit(a or b)
