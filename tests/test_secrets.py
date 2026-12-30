"""The secret scan must pass: no key-like string in tracked files or in the built dashboard."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_secret_scan():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "secret_scan.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
