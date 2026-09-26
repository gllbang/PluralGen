#!/usr/bin/env python3
"""Install the PluralGen overlay into an SGLang 0.5.17 environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
from importlib import metadata
from pathlib import Path


SUPPORTED_SGLANG_VERSION = "0.5.17"
EXPECTED_OVERLAY_FILES = 44
OVERLAY_ROOT = Path(__file__).resolve().parent / "sglang_overlay" / "sglang"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def overlay_files() -> list[Path]:
    files = sorted(path for path in OVERLAY_ROOT.rglob("*") if path.is_file())
    if len(files) != EXPECTED_OVERLAY_FILES:
        raise RuntimeError(
            f"expected {EXPECTED_OVERLAY_FILES} overlay files, found {len(files)}"
        )
    return files


def installed_sglang_root() -> Path:
    try:
        installed = metadata.version("sglang")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "SGLang is not installed; run 'pip install -r requirements.txt' first"
        ) from error
    if installed.split("+", 1)[0] != SUPPORTED_SGLANG_VERSION:
        raise RuntimeError(
            f"PluralGen requires SGLang {SUPPORTED_SGLANG_VERSION}, found {installed}"
        )

    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise RuntimeError("cannot locate the installed sglang package")
    root = Path(spec.origin).resolve().parent
    if not (root / "srt").is_dir():
        raise RuntimeError(f"invalid sglang package directory: {root}")
    return root


def verify_overlay(target_root: Path) -> list[str]:
    mismatches = []
    for source in overlay_files():
        relative = source.relative_to(OVERLAY_ROOT)
        target = target_root / relative
        if not target.is_file() or sha256(target) != sha256(source):
            mismatches.append(relative.as_posix())
    return mismatches


def install_overlay(target_root: Path) -> None:
    for source in overlay_files():
        relative = source.relative_to(OVERLAY_ROOT)
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.pluralgen.tmp")
        try:
            shutil.copyfile(source, temporary)
            os.chmod(temporary, source.stat().st_mode & 0o777)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify an existing overlay installation without modifying it",
    )
    args = parser.parse_args()

    try:
        target_root = installed_sglang_root()
        if not args.check:
            install_overlay(target_root)
        mismatches = verify_overlay(target_root)
        if mismatches:
            rendered = "\n  ".join(mismatches)
            raise RuntimeError(
                f"PluralGen overlay verification failed:\n  {rendered}"
            )
    except RuntimeError as error:
        parser.exit(1, f"error: {error}\n")
    print(
        f"PluralGen overlay verified: {EXPECTED_OVERLAY_FILES} files on "
        f"SGLang {SUPPORTED_SGLANG_VERSION}"
    )


if __name__ == "__main__":
    main()
