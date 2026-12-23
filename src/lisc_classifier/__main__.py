"""Lets `python -m lisc_classifier ...` do the same as `lisc ...`."""
import sys

from lisc_classifier.cli import main

sys.exit(main())
