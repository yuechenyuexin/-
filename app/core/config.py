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
CHUNK_SIZE = 150  #  legacy，重建索引时使用 metadata 动态分块参数
CHUNK_OVERLAP = 20
CHUNK_SIZE_DEFAULT = 300
CHUNK_OVERLAP_DEFAULT = 40
CHUNK_SIZE_LARGE = 500
CHUNK_OVERLAP_LARGE = 60
REBUILD_VECTORSTORE = False
K = 30
TEMPERATURE = 0.2

# Metadata 模块
MANIFEST_PATH = str(PROJECT_ROOT / "docs" / "manifest.yaml")
METADATA_CONFIDENCE_THRESHOLD = 0.6
METADATA_FILTER_ENABLED = True
METADATA_FILTER_MIN_RESULTS = 5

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

# LangGraph Checkpointer（Phase 3+）
USE_LANGGRAPH = True
CHECKPOINTER_BACKEND = "sqlite"  # memory | sqlite
CHECKPOINT_DB_PATH = "data/checkpoints.db"
SESSION_TTL = 3600  # 会话 TTL 规划项，独立于 CACHE_TTL

# Phase 5 细粒度 LangGraph（默认关闭，与粗粒度 Graph 等价切换）
USE_FINE_GRAINED_GRAPH = False