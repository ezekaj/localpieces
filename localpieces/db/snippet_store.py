"""Snippet CRUD operations."""
from __future__ import annotations
import uuid
import json
from datetime import datetime, timezone
from localpieces.db.engine import SQLiteEngine


class SnippetStore:
    """CRUD for snippets table."""

    def __init__(self, engine: SQLiteEngine):
        self.engine = engine

    def create(self, content: str, title: str = "", language: str = "plain_text",
               asset_type: str = "code", source: str = "manual", source_app: str = "",
               tags: list[str] | None = None, annotation: str = "",
               complexity_score: int = 0, dependencies: list[str] | None = None) -> dict:
        snippet_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        tags_json = json.dumps(tags or [])
        deps_json = json.dumps(dependencies or [])

        self.engine.execute(
            """INSERT INTO snippets (id, title, content, language, asset_type, source, source_app,
               tags, created_at, updated_at, annotation, complexity_score, dependencies)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (snippet_id, title, content, language, asset_type, source, source_app,
             tags_json, now, now, annotation, complexity_score, deps_json),
        )
        self.engine.commit()
        return self.get(snippet_id)

    def get(self, snippet_id: str) -> dict | None:
        row = self.engine.fetchone(
            "SELECT * FROM snippets WHERE id=? AND deleted=0", (snippet_id,)
        )
        return self._row_to_dict(row) if row else None

    def list_all(self, limit: int = 100, offset: int = 0,
                 language: str | None = None, asset_type: str | None = None) -> list[dict]:
        sql = "SELECT * FROM snippets WHERE deleted=0"
        params = []
        if language:
            sql += " AND language=?"
            params.append(language)
        if asset_type:
            sql += " AND asset_type=?"
            params.append(asset_type)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = self.engine.fetchall(sql, tuple(params))
        return [self._row_to_dict(r) for r in rows]

    def update(self, snippet_id: str, **kwargs) -> dict | None:
        allowed = {"title", "content", "language", "asset_type", "tags", "annotation",
                    "complexity_score", "dependencies"}
        fields = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
        if not fields:
            return self.get(snippet_id)

        if "tags" in fields and isinstance(fields["tags"], list):
            fields["tags"] = json.dumps(fields["tags"])
        if "dependencies" in fields and isinstance(fields["dependencies"], list):
            fields["dependencies"] = json.dumps(fields["dependencies"])

        fields["updated_at"] = datetime.now(timezone.utc).isoformat()

        set_clause = ", ".join(f"{k}=?" for k in fields)
        values = list(fields.values()) + [snippet_id]

        self.engine.execute(
            f"UPDATE snippets SET {set_clause} WHERE id=? AND deleted=0", tuple(values)
        )
        self.engine.commit()
        return self.get(snippet_id)

    def delete(self, snippet_id: str) -> bool:
        """Soft delete."""
        cursor = self.engine.execute(
            "UPDATE snippets SET deleted=1, updated_at=? WHERE id=? AND deleted=0",
            (datetime.now(timezone.utc).isoformat(), snippet_id),
        )
        self.engine.commit()
        return cursor.rowcount > 0

    def count(self) -> int:
        row = self.engine.fetchone("SELECT COUNT(*) as cnt FROM snippets WHERE deleted=0")
        return row["cnt"] if row else 0

    def count_by_type(self) -> dict:
        """Count assets grouped by asset_type."""
        rows = self.engine.fetchall(
            "SELECT asset_type, COUNT(*) as cnt FROM snippets WHERE deleted=0 GROUP BY asset_type"
        )
        return {r["asset_type"]: r["cnt"] for r in rows}

    def _row_to_dict(self, row) -> dict:
        d = dict(row)
        for field in ("tags", "dependencies"):
            if field in d and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except json.JSONDecodeError:
                    d[field] = []
        # Default for old rows missing new columns
        if "asset_type" not in d:
            d["asset_type"] = "code"
        if "complexity_score" not in d:
            d["complexity_score"] = 0
        if "dependencies" not in d:
            d["dependencies"] = []
        return d
