"""Repository secret-scanning tests."""

import json
import os
import re
import subprocess
from pathlib import Path

from qr.secrets import secret_lines

ROOT = Path(__file__).resolve().parents[1]


def test_no_secrets_scan():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=ROOT)
    failures = []
    for raw_path in tracked.split(b"\0"):
        if not raw_path or raw_path.startswith(b"corpus/"):
            continue
        path = os.fsdecode(raw_path)
        file = ROOT / path
        data = file.read_bytes() if file.is_file() else subprocess.check_output(
            ["git", "show", f":{path}"], cwd=ROOT
        )
        failures.extend(f"{path}:{number}" for number, _ in secret_lines(data))
    assert not failures, f"Key-shaped strings outside corpus: {', '.join(failures)}"


def test_corpus_has_only_known_examples():
    allowlist = json.loads((ROOT / "tests/corpus_secrets_allowlist.json").read_text("utf-8"))
    assert isinstance(allowlist, list)
    allowed = set()
    for entry in allowlist:
        assert entry.keys() == {"path", "line_hash"}
        assert entry["path"].startswith("corpus/")
        assert re.fullmatch(r"[0-9a-f]{64}", entry["line_hash"])
        allowed.add((entry["path"], entry["line_hash"]))
    failures = []
    for file in (ROOT / "corpus").rglob("*"):
        if file.is_file():
            path = file.relative_to(ROOT).as_posix()
            for number, digest in secret_lines(file.read_bytes()):
                if (path, digest) not in allowed:
                    failures.append(f"{path}:{number}")
    assert not failures, f"Unapproved key-shaped corpus lines: {', '.join(failures)}"
