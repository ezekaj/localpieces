"""Database schema - mirrors reverse-engineered Pieces OS tables."""
from localpieces.db.engine import SQLiteEngine

# Tables only - no indexes on new columns (those go after migrations)
TABLES_SQL = """
CREATE TABLE IF NOT EXISTS snippets (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    language TEXT DEFAULT 'plain_text',
    asset_type TEXT DEFAULT 'code',
    source TEXT DEFAULT 'manual',
    source_app TEXT DEFAULT '',
    tags TEXT DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    deleted INTEGER NOT NULL DEFAULT 0,
    annotation TEXT DEFAULT '',
    complexity_score INTEGER DEFAULT 0,
    dependencies TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS vectors (
    id TEXT PRIMARY KEY,
    snippet_id TEXT NOT NULL,
    embedding BLOB NOT NULL,
    model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    deleted INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (snippet_id) REFERENCES snippets(id)
);

CREATE TABLE IF NOT EXISTS archive_vectors (
    id TEXT PRIMARY KEY,
    snippet_id TEXT NOT NULL,
    embedding BLOB NOT NULL,
    model TEXT NOT NULL,
    archived_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS clipboard_history (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    source_app TEXT DEFAULT '',
    snippet_id TEXT,
    captured_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (snippet_id) REFERENCES snippets(id)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS corruption_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    record_id TEXT,
    error TEXT NOT NULL,
    logged_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    value TEXT NOT NULL,
    source TEXT DEFAULT 'chat',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

MIGRATIONS = [
    "ALTER TABLE snippets ADD COLUMN asset_type TEXT DEFAULT 'code'",
    "ALTER TABLE snippets ADD COLUMN complexity_score INTEGER DEFAULT 0",
    "ALTER TABLE snippets ADD COLUMN dependencies TEXT DEFAULT '[]'",
]

# Indexes created after migrations so columns exist
INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_snippets_language ON snippets(language);
CREATE INDEX IF NOT EXISTS idx_snippets_type ON snippets(asset_type);
CREATE INDEX IF NOT EXISTS idx_snippets_created ON snippets(created_at);
CREATE INDEX IF NOT EXISTS idx_snippets_deleted ON snippets(deleted);
CREATE INDEX IF NOT EXISTS idx_vectors_snippet ON vectors(snippet_id);
CREATE INDEX IF NOT EXISTS idx_vectors_deleted ON vectors(deleted);
CREATE INDEX IF NOT EXISTS idx_clipboard_hash ON clipboard_history(content_hash);
CREATE INDEX IF NOT EXISTS idx_clipboard_captured ON clipboard_history(captured_at);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_created ON chat_messages(created_at);
CREATE INDEX IF NOT EXISTS idx_chat_memories_key ON chat_memories(key);
"""


def init_schema(engine: SQLiteEngine):
    """Initialize all database tables and run migrations."""
    # 1. Create tables
    engine.conn.executescript(TABLES_SQL)
    engine.commit()
    # 2. Run migrations for existing DBs (adds new columns)
    for sql in MIGRATIONS:
        try:
            engine.execute(sql)
            engine.commit()
        except Exception:
            pass  # Column already exists
    # 3. Create indexes (safe now that all columns exist)
    engine.conn.executescript(INDEXES_SQL)
    engine.commit()
