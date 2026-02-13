"""Import/Export service - bulk operations for snippets."""
from __future__ import annotations
import csv
import io
import json
import logging
from localpieces.services.asset_service import AssetService

logger = logging.getLogger(__name__)


class ImportExportService:
    """Bulk import/export of assets."""

    def __init__(self, asset_service: AssetService):
        self.assets = asset_service

    def export_json(self, limit: int = 1000) -> dict:
        """Export all assets as JSON."""
        assets = self.assets.list_assets(limit=limit)
        return {"assets": assets, "count": len(assets), "format": "json"}

    def export_csv(self, limit: int = 1000) -> str:
        """Export all assets as CSV string."""
        assets = self.assets.list_assets(limit=limit)
        if not assets:
            return ""
        output = io.StringIO()
        fields = ["id", "title", "language", "asset_type", "content", "tags", "created_at"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for a in assets:
            row = dict(a)
            if isinstance(row.get("tags"), list):
                row["tags"] = ",".join(row["tags"])
            writer.writerow(row)
        return output.getvalue()

    def import_json(self, data: list[dict]) -> dict:
        """Import assets from a JSON array."""
        created = 0
        errors = 0
        for item in data:
            try:
                self.assets.create_asset(
                    content=item.get("content", ""),
                    title=item.get("title", ""),
                    language=item.get("language", ""),
                    tags=item.get("tags", []),
                    annotation=item.get("annotation", ""),
                )
                created += 1
            except Exception as e:
                logger.error(f"Import error: {e}")
                errors += 1
        return {"created": created, "errors": errors}

    def import_csv(self, csv_text: str) -> dict:
        """Import assets from CSV text."""
        reader = csv.DictReader(io.StringIO(csv_text))
        items = []
        for row in reader:
            tags = [t.strip() for t in row.get("tags", "").split(",") if t.strip()]
            items.append({
                "content": row.get("content", ""),
                "title": row.get("title", ""),
                "language": row.get("language", ""),
                "tags": tags,
            })
        return self.import_json(items)
