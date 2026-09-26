from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def portable_path(value: str | os.PathLike[str] | None) -> str | None:
    """Return a reproducible path label without machine or account details."""
    if value is None:
        return None
    raw = os.fspath(value)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        return path.as_posix()
    resolved = path.resolve(strict=False)
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return f"external/{resolved.name}" if resolved.name else "external"


def portable_arguments(arguments: Iterable[str]) -> list[str]:
    """Replace absolute path arguments with portable labels."""
    sanitized: list[str] = []
    for argument in map(str, arguments):
        if Path(argument).expanduser().is_absolute():
            sanitized.append(str(portable_path(argument)))
            continue
        if "=" in argument:
            name, value = argument.split("=", 1)
            if Path(value).expanduser().is_absolute():
                argument = f"{name}={portable_path(value)}"
        sanitized.append(argument)
    return sanitized


def portable_command(arguments: Iterable[str]) -> str:
    """Render a portable command suitable for persisted metadata."""
    return shlex.join(portable_arguments(arguments))


def sanitize_metadata(value):
    """Recursively anonymize absolute paths in persisted metadata."""
    if isinstance(value, dict):
        return {key: sanitize_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, str) and Path(value).expanduser().is_absolute():
        return portable_path(value)
    return value
