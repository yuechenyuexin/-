"""读取 docs/manifest.yaml"""

from pathlib import Path
from typing import Dict

import yaml

from app.core.config import MANIFEST_PATH
from app.core.metadata.schema import DocumentMeta
from app.utils.logger import log_info


def load_manifest(manifest_path: str | Path | None = None) -> Dict[str, DocumentMeta]:
    path = Path(manifest_path or MANIFEST_PATH)
    if not path.exists():
        log_info(f"未找到 manifest: {path}，将仅使用规则推断文档级 metadata")
        return {}

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    result: Dict[str, DocumentMeta] = {}
    for entry in data.get("documents", []):
        filename = entry.get("filename")
        if not filename:
            continue
        meta = DocumentMeta(
            doc_category=entry.get("doc_category", "general"),
            product_domain=entry.get("product_domain", "general"),
            material_types=entry.get("material_types", ""),
            doc_title=entry.get("doc_title", filename),
            doc_version=entry.get("doc_version", "v1.0"),
            language=entry.get("language", "zh"),
            chunk_strategy=entry.get("chunk_strategy", "default"),
        )
        result[filename] = meta

    log_info(f"已从 manifest 加载 {len(result)} 份文档 metadata")
    return result
