from collections import defaultdict
from typing import List, Dict, Literal
import time
from app.core.config import CACHE_TTL, DIALOGUE_MAX_HISTORY
from app.utils.logger import log_info

# 限定角色只能是这两个，避免传错
RoleType = Literal["user", "assistant"]


class ConversationManager:
    """多轮对话历史管理（内存版，后期可换Redis）"""

    def __init__(self):
        self.sessions: Dict[str, List[Dict]] = defaultdict(list)
        # 从配置读取，统一管理
        self.max_history = DIALOGUE_MAX_HISTORY  # 建议设10
        self.expire_seconds = CACHE_TTL  # 会话过期时间

    def add_message(self, session_id: str, role: RoleType, content: str):
        """添加一条消息（自动去空、防错误输入）"""
        # 空内容不存储
        if not content or not content.strip():
            return

        self.sessions[session_id].append({
            "role": role,
            "content": content.strip(),
            "timestamp": time.time()
        })

        # 保留最近N轮对话（user+assistant为一轮）
        max_messages = self.max_history * 2
        if len(self.sessions[session_id]) > max_messages:
            self.sessions[session_id] = self.sessions[session_id][-max_messages:]

        log_info(f"会话 {session_id[-6:]} 添加 {role} 消息")

    def get_history(self, session_id: str, last_n: int = None) -> List[Dict]:
        """获取最近N轮对话，默认取全部保留的历史"""
        if session_id not in self.sessions:
            return []

        # 自动清理过期消息（优化点）
        self._clean_expired(session_id)

        history = self.sessions[session_id]
        # 不指定则返回所有保留的历史
        if last_n is None:
            return history
        return history[-last_n * 2:]

    def _clean_expired(self, session_id: str):
        """清理过期的会话消息（私有方法）"""
        current_time = time.time()
        valid_messages = [
            msg for msg in self.sessions[session_id]
            if current_time - msg["timestamp"] < self.expire_seconds
        ]
        self.sessions[session_id] = valid_messages

    def clear(self, session_id: str):
        """清空指定会话"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            log_info(f"已清空会话 {session_id[-6:]}")
    # 这里的 clear() 函数是用来后面前端用户触发删除对话窗口之类的，后端能用来调用的一个接口


# 全局单例实例，全项目共用
conversation_manager = ConversationManager()