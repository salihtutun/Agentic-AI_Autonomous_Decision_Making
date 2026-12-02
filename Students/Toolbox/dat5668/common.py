"""Shared helpers: course data, reading source code."""
from __future__ import annotations

import inspect
import urllib.request
from pathlib import Path

__all__ = ["course_data", "show_source", "DRIVE_DATA_FOLDER", "GITHUB_DATA"]

DRIVE_DATA_FOLDER = "/content/drive/MyDrive/DAT5668/data"
GITHUB_DATA = ("https://raw.githubusercontent.com/salihtutun/"
               "Agentic-AI_Autonomous_Decision_Making/main/assets/data/")


def course_data(name: str) -> Path:
    """Path to a course CSV: Drive, then local folders, then a download from the course GitHub."""
    for base in (Path(DRIVE_DATA_FOLDER), Path("data"), Path("../../assets/data"), Path("assets/data"),
                 Path("../assets/data"), Path("/content/data"), Path("../data")):
        if (base / name).exists():
            return base / name
    dest = Path("/content/data") if Path("/content").exists() else Path("data")
    dest.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(GITHUB_DATA + name, dest / name)
    return dest / name


def show_source(obj):
    """Print the source code of any toolkit function or class (read it, don't retype it)."""
    print(inspect.getsource(obj))
