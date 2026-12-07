# app/src/init_member_db.py
import sqlite3
from contextlib import closing
from pathlib import Path

memory_db = Path(__file__).parent/ "app" / "data" / "sql" / "member_memory.db"

conn = sqlite3.connect(memory_db)

create = """

CREATE TABLE memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    fact       TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

conn.execute(create)
conn.commit()
conn.close()