from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# ================== 项目根目录自动计算（关键修复） ==================
# 当前文件是 app/core/config.py，所以向上两级就是项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent.absolute()

# ================== 全局配置 ==================
DOCS_DIR = str(PROJECT_ROOT / "docs")
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")

# 向量模块参数
CHUNK_SIZE = 150
CHUNK_OVERLAP = 20
REBUILD_VECTORSTORE = False
K = 30
TEMPERATURE = 0.2

# 缓存模块参数
CACHE_ENABLED = True
CACHE_THRESHOLD = 0.7
CACHE_TTL = 3600
CACHE_MAX_SIZE = 200

# LLM参数
API_KEY = os.getenv("MY_API_KEY")
BASE_URL = os.getenv("MY_BASE_URL")
EMBEDDING_MODEL = os.getenv("MY_EMBEDDING_MODEL")

# 多轮对话参数
DIALOGUE_MAX_HISTORY = 10