from app.utils.logger import log_info

# 专属业务关键词（可随时扩充）
KEYWORDS = {
    "knowledge": ["原因", "如何", "是什么", "滑牙", "螺丝", "自攻", "解决", "文档", "知识库", "装配", "扭矩", "塑胶"],
    "chitchat": ["你好", "谢谢", "再见", "你是谁", "聊天", "在吗"],
    "clarify": ["详细说", "举例", "解释一下", "再说一遍"]
}

def detect_intent(query: str) -> str:
    """
    简单意图识别（关键词匹配）
    返回：knowledge(知识查询) / chitchat(闲聊) / clarify(澄清追问)
    """
    # 空内容直接默认知识查询
    if not query or not query.strip():
        log_info(f"意图识别 -> 空输入，默认知识查询")
        return "knowledge"

    query_clean = query.strip()

    # 优先匹配核心：知识库查询
    for kw in KEYWORDS["knowledge"]:
        if kw in query_clean:
            log_info(f"意图识别 -> 知识查询")
            return "knowledge"

    # 匹配闲聊
    for kw in KEYWORDS["chitchat"]:
        if kw in query_clean:
            log_info(f"意图识别 -> 闲聊")
            return "chitchat"

    # 匹配澄清追问
    for kw in KEYWORDS["clarify"]:
        if kw in query_clean:
            log_info(f"意图识别 -> 澄清/追问")
            return "clarify"

    # 终极兜底：结合知识库返回
    log_info(f"意图识别 -> 无匹配关键词，默认知识库")
    return "knowledge"


if __name__ == "__main__":
    query = "今天天气怎么样？"
    intent = detect_intent(query)
    print(intent)
