"""Chinese RAG prompt template."""

from src.vector_store import SearchResult


def build_context(results: list[SearchResult]) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[片段 {index} | 页码: 第 {result.chunk.page_number} 页 | 相似度: {result.score:.4f}]",
                    result.chunk.text,
                ]
            )
        )
    return "\n\n".join(blocks)


def build_rag_prompt(question: str, results: list[SearchResult]) -> str:
    """Build a grounded Chinese prompt for paper QA and summarization."""
    context = build_context(results)
    return f"""你是一个严谨的科研论文阅读助手。请根据给定的论文检索片段回答用户问题。

必须遵守以下规则：
1. 只能使用“检索片段”中提供的信息回答，不要编造论文中没有出现的内容。
2. 如果当前片段无法支持回答，请明确说明：“当前检索片段中未提供足够信息”。
3. 回答应使用中文，结构清晰，适合科研论文阅读笔记。
4. 当你引用具体信息时，请尽量标注来源页码，例如“（第 3 页）”。
5. 如果问题要求总结，请先给出概括，再列出要点。

用户问题：
{question}

检索片段：
{context if context else "无可用检索片段。"}

请给出回答：
"""


DEFAULT_QUESTION_TEMPLATES = [
    "这篇论文主要解决什么问题？",
    "这篇论文的核心创新点是什么？",
    "请总结这篇论文的方法流程。",
    "这篇论文使用了哪些实验和评价指标？",
    "这篇论文有哪些局限性？",
    "请生成一份中文论文阅读笔记。",
]

