"""Phase 1：重建向量库并生成 metadata QA 报告"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app.core.config as config  # noqa: E402

config.REBUILD_VECTORSTORE = True

from app.core.vectorstore import init_vectorstore  # noqa: E402
from app.core.metadata.qa_sample import build_qa_report  # noqa: E402


def main():
    vectorstore, chunks = init_vectorstore()
    print(f"Rebuild done: {len(chunks)} chunks, collection={vectorstore._collection.name}")
    report = build_qa_report(chunks)
    print(f"QA sample: {report['sample_size']} chunks")
    print(f"Sources: {report['annotation_source_distribution']}")
    print(f"High confidence ratio in sample: {report['high_confidence_ratio_in_sample']}")


if __name__ == "__main__":
    main()
