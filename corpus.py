"""Load the Markdown guides of Labs 02-08 from the CSAI302 course repository."""
from pathlib import Path

LAB_FOLDERS = ["lab02", "lab03", "lab04", "lab05", "lab06", "lab07", "lab08"]


def load_documents(repo_root, labs=LAB_FOLDERS):
    """Return a list of (relative_path, text) for every .md file in the chosen labs.

    Paths use forward slashes and are relative to repo_root, e.g. 'labs/lab08/README.md'.
    """
    root = Path(repo_root)
    labs_dir = root / "labs"
    if not labs_dir.is_dir():
        raise FileNotFoundError(
            f"'{labs_dir}' not found. Clone the course repo first:\n"
            "  git clone https://github.com/7ossam-amir/csai302-course")
    docs = []
    for lab in labs:
        for path in sorted((labs_dir / lab).rglob("*.md")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                docs.append((path.relative_to(root).as_posix(), text))
    return docs
