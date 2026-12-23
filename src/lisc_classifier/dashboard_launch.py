"""`lisc dashboard`: start the dashboard the way Streamlit needs it started."""
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent / "dashboard_app.py"


def command(argv=None):
    """The command line that starts Streamlit on dashboard_app.py (usage statistics switched off)."""
    argv = [] if argv is None else list(argv)
    return [sys.executable, "-m", "streamlit", "run", str(APP), "--browser.gatherUsageStats=false", "--", *argv]


def main(argv=None):
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('The dashboard needs Streamlit. Install it with:  pip install "linkedin-saved-classifier[dashboard]"',
              file=sys.stderr)
        return 1
    return subprocess.call(command(argv))


if __name__ == "__main__":
    sys.exit(main())
