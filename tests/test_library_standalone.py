"""Standalone import and verification tests for the quotecheck package."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_python(code, cwd):
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT)],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_importing_quotecheck_pulls_in_no_qr_or_provider_modules():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import quotecheck
bad = sorted(
    name
    for name in sys.modules
    if name == "qr"
    or name.startswith("qr.")
    or "provider" in name.lower()
)
assert not bad, bad
"""
    run_python(code, ROOT / "tests")


def test_verify_works_with_nothing_but_the_package():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from quotecheck import Claim, verify

page = "Alpha beta gamma delta epsilon zeta theta iota."
pages = {"synthetic.md": page}
claim = Claim(sentence=page, quote=page, source_id="synthetic.md")
verdict = verify(claim, pages, frozenset(pages))
assert verdict.ok
assert verdict.reasons == ()
assert verdict.missing == ()
bad = sorted(
    name
    for name in sys.modules
    if name == "qr"
    or name.startswith("qr.")
    or "provider" in name.lower()
)
assert not bad, bad
"""
    run_python(code, ROOT / "tests")
