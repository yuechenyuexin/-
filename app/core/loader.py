from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
import re
import os
from app.core.config import DOCS_DIR
from app.utils.logger import log_info, log_error

import logging
import warnings
logging.getLogger("pdfminer").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="Could not get FontBBox")


def clean_whitespace(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_documents():
    log_info("正在加载文档")

    try:
        loader = DirectoryLoader(
            DOCS_DIR,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True,
            recursive=True
        )

        docs = loader.load()
        log_info(f"原始加载完成，共{len(docs)}页文档")

        valid_docs = []
        for doc in docs:
            doc.page_content = clean_whitespace(doc.page_content)
            doc.metadata['filename'] = os.path.basename(doc.metadata['source'])
            if doc.page_content:
                valid_docs.append(doc)

        log_info(f"总共加载并清洗{len(docs)}段文本内容")
        return valid_docs
    except Exception as e:
        log_error(f"文档加载失败：{str(e)}")
        return []

# ================== 测试代码 ==================
if __name__ == "__main__":
    print("🚀 开始测试 load_documents() 函数...\n")

    docs = load_documents()

    for i, doc in enumerate(docs[:10]):
        print(f"文档：{doc.metadata['filename']}, 总文本长度：{len(doc.page_content)}")
        print(f"第{i+1}个doc的内容是：{doc.page_content}")


