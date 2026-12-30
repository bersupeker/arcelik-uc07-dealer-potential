"""secret_scan.py - fail if anything that looks like an Anthropic key is in a tracked (or trackable) file
or in the built dashboard, and check that .env is git-ignored.

Run:  python scripts/secret_scan.py      (exit 1 on a finding)
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = re.compile(rb"sk-ant-[A-Za-z0-9_\-]{8,}")
ENV_ASSIGN = re.compile(rb"ANTHROPIC_API_KEY[ \t]*=[ \t]*['\"]?[A-Za-z0-9_\-]{8,}")


def files():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    tracked = git("ls-files")
    untracked = git("ls-files", "--others", "--exclude-standard")       # would be added by `git add -A`
    out = {f for f in tracked + untracked if f}
    out.add("dashboard/index.html")
    return sorted(out)


def main():
    findings = []
    for f in files():
        p = os.path.join(ROOT, f)
        if not os.path.isfile(p) or f.endswith((".joblib", ".png", ".pdf", ".xlsx")):
            continue
        data = open(p, "rb").read()
        for rx in (KEY, ENV_ASSIGN):
            for m in rx.finditer(data):
                line = data[:m.start()].count(b"\n") + 1
                findings.append(f"{f}:{line}: {m.group()[:14].decode(errors='replace')}…")
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode == 0
    if not ignored:
        findings.append(".env is NOT git-ignored")
    n = len(files())
    if findings:
        print("SECRET SCAN FAILED:\n  " + "\n  ".join(findings))
        sys.exit(1)
    print(f"secret scan: {n} tracked/trackable files + dashboard/index.html clean; .env is git-ignored")


if __name__ == "__main__":
    main()
