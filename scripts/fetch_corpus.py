"""Fetch and pin the FastAPI English documentation corpus."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS_SUBDIR = Path("docs/en/docs")


def repo_url(repo: str) -> str:
    if repo.startswith(("https://", "http://", "git@")) or repo.endswith(".git"):
        return repo
    return f"https://github.com/{repo}.git"


def licence_line(license_path: Path) -> str:
    for line in license_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return "UNKNOWN"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="fastapi/fastapi")
    parser.add_argument("--ref", default="master")
    parser.add_argument("--out", type=Path, default=Path("corpus"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    out: Path = args.out
    url = repo_url(args.repo)
    print(f"Plan: resolve {args.repo}@{args.ref} to a commit SHA via a shallow clone.")
    print(f"Plan: shallow-clone {url} at {args.ref} into a temporary directory.")
    print(f"Plan: copy {DOCS_SUBDIR.as_posix()}/**/*.md into {out}, preserving paths.")
    print(f"Plan: write {out / 'SOURCE.md'} and copy the repository LICENSE to {out / 'LICENSE'}.")

    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"Refusing to overwrite existing corpus at {out}; pass --force to replace it.")
        return 1

    with tempfile.TemporaryDirectory(prefix="qr-fetch-") as tmp:
        clone_dir = Path(tmp) / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                args.ref,
                "--single-branch",
                url,
                str(clone_dir),
            ],
            check=True,
        )
        sha = subprocess.check_output(
            ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        print(f"Resolved {args.ref} to {sha}")

        docs_dir = clone_dir / DOCS_SUBDIR
        if not docs_dir.is_dir():
            print(f"Refused: {DOCS_SUBDIR.as_posix()} not found in {args.repo}@{sha}.")
            return 1
        markdown_files = sorted(path for path in docs_dir.rglob("*.md") if path.is_file())
        if not markdown_files:
            print(f"Refused: no markdown files found under {DOCS_SUBDIR.as_posix()}.")
            return 1

        license_source = clone_dir / "LICENSE"
        if not license_source.is_file():
            print(f"Refused: LICENSE not found in {args.repo}@{sha}.")
            return 1
        license_text = licence_line(license_source)

        out.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        for source in markdown_files:
            relative = source.relative_to(docs_dir)
            destination = out / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            total_bytes += source.stat().st_size
        shutil.copy2(license_source, out / "LICENSE")

        source_md = (
            "---\n"
            f"repo: {args.repo}\n"
            f"ref: {args.ref}\n"
            f"commit: {sha}\n"
            f"pages: {len(markdown_files)}\n"
            f"bytes: {total_bytes}\n"
            f"licence: {license_text}\n"
            "---\n"
        )
        (out / "SOURCE.md").write_text(source_md, encoding="utf-8")
        print(
            f"Copied {len(markdown_files)} pages ({total_bytes} bytes) from {args.repo}@{sha} "
            f"into {out}."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
