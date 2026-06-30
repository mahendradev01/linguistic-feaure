from __future__ import annotations

import json
from pathlib import Path

from app.config.settings import Settings, get_settings
from app.core.domain.entities import AuditRecord
from app.shared.utils import utc_now


class AuditSystem:
    """Module 16: Immutable audit logging."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def log(self, record: AuditRecord) -> str:
        path = self.settings.audit_dir / f"{record.search_id}.json"
        with path.open("w", encoding="utf-8") as handle:
            handle.write(record.model_dump_json(indent=2))
        return str(path)

    def get(self, search_id: str) -> AuditRecord | None:
        path = self.settings.audit_dir / f"{search_id}.json"
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as handle:
            return AuditRecord.model_validate_json(handle.read())

    def list_recent(self, limit: int = 50) -> list[AuditRecord]:
        records: list[AuditRecord] = []
        for path in sorted(self.settings.audit_dir.glob("*.json"), reverse=True)[:limit]:
            with path.open(encoding="utf-8") as handle:
                records.append(AuditRecord.model_validate_json(handle.read()))
        return records
