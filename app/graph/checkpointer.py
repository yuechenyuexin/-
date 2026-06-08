"""Checkpointer 工厂：memory / sqlite"""

from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from app.core.config import CHECKPOINT_DB_PATH, CHECKPOINTER_BACKEND, PROJECT_ROOT
from app.utils.logger import log_info


def _resolve_db_path() -> Path:
    path = Path(CHECKPOINT_DB_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def get_checkpointer() -> BaseCheckpointSaver:
    backend = CHECKPOINTER_BACKEND.lower()

    if backend == "memory":
        log_info("Checkpointer: MemorySaver（进程内，重启丢失）")
        return MemorySaver()

    if backend == "sqlite":
        db_path = _resolve_db_path()
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        log_info(f"Checkpointer: SqliteSaver（{db_path}）")
        return saver

    raise ValueError(
        f"不支持的 CHECKPOINTER_BACKEND={CHECKPOINTER_BACKEND!r}，"
        "可选: memory | sqlite"
    )
