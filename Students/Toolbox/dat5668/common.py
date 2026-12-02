"""Shared helpers: course data, reading source code."""
from __future__ import annotations  # Lets us use forward references in type hints (Python 3.7+ style)

import inspect  # Used by show_source to pull function/class source text
import urllib.request  # Downloads CSV files when they are not on disk yet
from pathlib import Path  # Cross-platform file paths

__all__ = ["course_data", "show_source", "DRIVE_DATA_FOLDER", "GITHUB_DATA"]  # Public API of this module

# Colab path where students mount Google Drive and store course CSVs
DRIVE_DATA_FOLDER = "/content/drive/MyDrive/DAT5668/data"
# Fallback: raw CSV files on the course GitHub repo (no API key needed)
GITHUB_DATA = ("https://raw.githubusercontent.com/salihtutun/"
               "Agentic-AI_Autonomous_Decision_Making/main/assets/data/")


def course_data(name: str) -> Path:
    """Path to a course CSV: Drive, then local folders, then a download from the course GitHub."""
    # Try each known folder in order — first hit wins so Colab Drive beats a stale local copy
    for base in (Path(DRIVE_DATA_FOLDER), Path("data"), Path("../../assets/data"), Path("assets/data"),
                 Path("../assets/data"), Path("/content/data"), Path("../data")):
        if (base / name).exists():
            return base / name
    # Nothing local: pick a write folder (Colab vs laptop) and download once
    dest = Path("/content/data") if Path("/content").exists() else Path("data")
    dest.mkdir(parents=True, exist_ok=True)  # Create folder if missing
    urllib.request.urlretrieve(GITHUB_DATA + name, dest / name)  # Save file under dest/name
    return dest / name


def show_source(obj):
    """Print the source code of any toolkit function or class (read it, don't retype it)."""
    print(inspect.getsource(obj))  # Pretty-prints the real .py definition for study in the notebook