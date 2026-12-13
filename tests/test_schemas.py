from __future__ import annotations

from pathlib import Path

from varia_common.schemas import EXPORTED, export_schemas


def test_export_schemas(tmp_path: Path) -> None:
    written = export_schemas(tmp_path)
    assert len(written) == len(EXPORTED)
    assert all(p.stat().st_size > 0 for p in written)
