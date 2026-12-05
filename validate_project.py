"""Static and data-integrity checks for the MovieLens 32M notebook project."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK_SCRIPT = ROOT / "movie_rating_analysis (1).py"
DATA_DIR = ROOT / "ml-32m"
EXPECTED_HEADERS = {
    "ratings.csv": ["userId", "movieId", "rating", "timestamp"],
    "movies.csv": ["movieId", "title", "genres"],
    "tags.csv": ["userId", "movieId", "tag", "timestamp"],
    "links.csv": ["movieId", "imdbId", "tmdbId"],
}


def validate_python_sources() -> None:
    source = NOTEBOOK_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(NOTEBOOK_SCRIPT))

    streamlit_source = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "STREAMLIT_APP" for target in node.targets):
            streamlit_source = ast.literal_eval(node.value)
            break

    if not isinstance(streamlit_source, str):
        raise ValueError("STREAMLIT_APP was not found as a static string")

    compile(streamlit_source, "<embedded-streamlit-app>", "exec")


def validate_csv_headers() -> None:
    for filename, expected in EXPECTED_HEADERS.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing required dataset file: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            actual = next(csv.reader(handle), None)
        if actual != expected:
            raise ValueError(f"Unexpected header in {filename}: {actual!r}")


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_checksums() -> None:
    checksum_path = DATA_DIR / "checksums.txt"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Missing checksum manifest: {checksum_path}")

    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, filename = line.split(maxsplit=1)
        path = DATA_DIR / filename
        actual = md5_file(path)
        if actual.lower() != expected.lower():
            raise ValueError(f"Checksum mismatch for {filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip full-file MD5 checks while still checking source and CSV headers.",
    )
    args = parser.parse_args()

    validate_python_sources()
    validate_csv_headers()
    if not args.quick:
        validate_checksums()

    mode = "quick" if args.quick else "full"
    print(f"Movie rating project validation passed ({mode}).")


if __name__ == "__main__":
    main()
