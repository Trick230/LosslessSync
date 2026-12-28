"""Unit tests of the pure building blocks (fast, no media, no lls-dsp), one file per theme."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
