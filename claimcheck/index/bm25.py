"""Lexical retrieval with SQLite FTS5.

Why SQLite rather than a search server: it is in the standard library, the
index is one file, and FTS5 implements Okapi BM25 natively. For a few million
passages that is enough, and it makes the project runnable with zero services.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

# FTS5 treats these as syntax; a user claim must not be able to break the query.
_FTS_SPECIAL = re.compile(r"[^\w\s]")


def _sanitise(query: str) -> str:
    terms = [t for t in _FTS_SPECIAL.sub(" ", query).split() if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in terms)


class Bm25Index:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
        return self._conn

    def build(self, passages: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        c = self.conn
        c.execute("PRAGMA journal_mode=WAL")
        # Unicode61 with diacritic folding; porter stemming helps recall on
        # 'reduces/reduced/reduction'.
        c.execute("""CREATE VIRTUAL TABLE passages USING fts5(
                       passage_id UNINDEXED, text, title,
                       tokenize='porter unicode61 remove_diacritics 2')""")
        c.executemany(
            "INSERT INTO passages (passage_id, text, title) VALUES (?,?,?)",
            passages[["passage_id", "text", "title"]].itertuples(index=False, name=None),
        )
        c.commit()
        c.execute("INSERT INTO passages(passages) VALUES('optimize')")
        c.commit()

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        q = _sanitise(query)
        if not q:
            return []
        # bm25() returns a negative score in SQLite (lower = better); flip it.
        rows = self.conn.execute(
            "SELECT passage_id, -bm25(passages, 1.0, 0.6) AS s FROM passages "
            "WHERE passages MATCH ? ORDER BY s DESC LIMIT ?",
            (q, k),
        ).fetchall()
        return [(pid, float(s)) for pid, s in rows]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
