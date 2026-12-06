"""Word-based chunking with overlap; keeps the nearest Markdown heading."""
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")


@dataclass
class Chunk:
    chunk_id: str      # unique, e.g. "c0007"
    source: str        # source file path
    heading: str       # nearest section heading ("" if none)
    text: str          # chunk text (never empty)


def _sections(text):
    """Split markdown into (heading, body_text) sections; skips headings inside code fences."""
    sections, heading, buf, in_fence = [], "", [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            sections.append((heading, "\n".join(buf)))
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    sections.append((heading, "\n".join(buf)))
    return sections


def chunk_documents(docs, chunk_size=100, overlap=20):
    """Split (path, text) documents into chunks of `chunk_size` words with `overlap` words shared
    between consecutive chunks of the same section. Empty chunks are never produced."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    step = chunk_size - overlap
    chunks = []
    for path, text in docs:
        for heading, body in _sections(text):
            words = body.split()
            start = 0
            while start < len(words):
                piece = " ".join(words[start:start + chunk_size]).strip()
                if piece:
                    chunks.append(Chunk(f"c{len(chunks):04d}", path, heading, piece))
                if start + chunk_size >= len(words):
                    break
                start += step
    return chunks
