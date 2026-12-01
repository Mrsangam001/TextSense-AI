"""Short SQLite transactions for a single-user local application."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

PAGE_SIZE = 20


@contextmanager
def connection(path):
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with connection(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY,
            text TEXT NOT NULL,
            label TEXT NOT NULL CHECK(label IN ('Positive','Negative')),
            confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
            inference_ms REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT(strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        )""")


def save(path, rows):
    with connection(path) as db:
        # One transaction protects the whole CSV from a partial write.
        db.executemany("""INSERT INTO predictions(text, label, confidence, inference_ms)
                          VALUES(:text, :label, :confidence, :inference_ms)""", rows)


def history(path, query, label, page):
    where = "WHERE instr(lower(text),lower(?)) > 0 AND (?='' OR label=?)"
    params = (query, label, label)
    with connection(path) as db:
        db.execute("BEGIN")
        total = db.execute("SELECT count(*) FROM predictions " + where, params).fetchone()[0]
        rows = db.execute("SELECT * FROM predictions " + where + " ORDER BY id DESC LIMIT ? OFFSET ?",
                          (*params, PAGE_SIZE, (page - 1) * PAGE_SIZE)).fetchall()
    return {"rows": [dict(row) for row in rows], "total": total, "page_size": PAGE_SIZE}


def delete(path, record_id):
    with connection(path) as db:
        return db.execute("DELETE FROM predictions WHERE id=?", (record_id,)).rowcount == 1


def stats(path):
    today = datetime.now(timezone.utc).date()
    dates = [(today - timedelta(days=offset)).isoformat() for offset in reversed(range(7))]
    with connection(path) as db:
        db.execute("BEGIN")
        row = db.execute("""SELECT count(*) AS total, count(CASE WHEN label='Positive' THEN 1 END) AS positive,
                         count(CASE WHEN label='Negative' THEN 1 END) AS negative, avg(confidence) AS average
                         FROM predictions""").fetchone()
        counts = dict(db.execute("""SELECT substr(created_at,1,10), count(*) FROM predictions
                                    WHERE created_at >= ? GROUP BY substr(created_at,1,10)""", (dates[0],)))
    return {**dict(row), "days": [{"date": date, "count": counts.get(date, 0)} for date in dates]}
