"""Streamlit app for RAG-based scientific paper QA and summarization."""

from __future__ import annotations

import hashlib
import os

from dotenv import load_dotenv
import streamlit as st

from src.embedder import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
from src.llm_client import LLMResponse, OpenAICompatibleClient
from src.pdf_loader import load_pdf_pages
from src.prompt_template import DEFAULT_QUESTION_TEMPLATES, build_rag_prompt
from src.text_splitter import split_pages
from src.vector_store import build_vector_store


load_dotenv()


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name=model_name)


def make_document_key(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
) -> str:
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    return f"{filename}:{digest}:{chunk_size}:{overlap}:{embedding_model}"


def build_index(
    pdf_bytes: bytes,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
) -> dict:
    pages = load_pdf_pages(pdf_bytes)
    if not pages:
        raise ValueError("未能从 PDF 中提取到文本，请检查该 PDF 是否为扫描版或图片版。")

    chunks = split_pages(pages, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("文本切分后没有生成有效 chunk。")

    embedder = get_embedder(embedding_model)
    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
    vector_store = build_vector_store(chunks, embeddings)

    return {
        "pages": pages,
        "chunks": chunks,
        "embedder": embedder,
        "vector_store": vector_store,
    }


def render_retrieved_chunks(results) -> None:
    st.subheader("检索引用片段")
    if not results:
        st.info("没有检索到相关片段。")
        return

    for index, result in enumerate(results, start=1):
        title = f"片段 {index} · 第 {result.chunk.page_number} 页 · 相似度 {result.score:.4f}"
        with st.expander(title, expanded=index == 1):
            st.write(result.chunk.text)


def main() -> None:
    st.set_page_config(
        page_title="RAG Paper Assistant",
        layout="wide",
    )

    st.title("RAG Paper Assistant")
    st.caption("基于 PDF 解析、Sentence-Transformers、FAISS 和 OpenAI-compatible API 的科研论文问答原型")

    with st.sidebar:
        st.header("参数设置")
        chunk_size = st.slider("chunk_size", min_value=300, max_value=2000, value=900, step=100)
        overlap = st.slider("overlap", min_value=0, max_value=500, value=150, step=50)
        top_k = st.slider("top_k", min_value=1, max_value=10, value=5, step=1)
        embedding_model = st.text_input("Embedding 模型", value=DEFAULT_EMBEDDING_MODEL)

        st.divider()
        st.header("LLM 配置")
        api_key_configured = bool(os.getenv("LLM_API_KEY", "").strip())
        st.write("API Key：", "已配置" if api_key_configured else "未配置")
        st.write("Model：", os.getenv("LLM_MODEL", "gpt-4o-mini"))

    if overlap >= chunk_size:
        st.error("overlap 必须小于 chunk_size。")
        return

    uploaded_file = st.file_uploader("上传科研论文 PDF", type=["pdf"])
    if uploaded_file is None:
        st.info("请先上传一篇 PDF 论文。项目不会内置或上传任何真实论文 PDF。")
        return

    pdf_bytes = uploaded_file.getvalue()
    document_key = make_document_key(
        pdf_bytes=pdf_bytes,
        filename=uploaded_file.name,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_model=embedding_model,
    )

    if st.session_state.get("document_key") != document_key:
        with st.spinner("正在解析 PDF、生成 embedding 并建立 FAISS 索引..."):
            try:
                st.session_state["document_state"] = build_index(
                    pdf_bytes=pdf_bytes,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    embedding_model=embedding_model,
                )
                st.session_state["document_key"] = document_key
            except Exception as exc:
                st.error(f"构建索引失败：{exc}")
                return

    document_state = st.session_state["document_state"]
    pages = document_state["pages"]
    chunks = document_state["chunks"]
    embedder = document_state["embedder"]
    vector_store = document_state["vector_store"]

    st.success(f"已解析 {len(pages)} 个含文本页面，生成 {len(chunks)} 个 chunks。")

    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        st.subheader("问题")
        selected_question = st.selectbox("默认问题模板", DEFAULT_QUESTION_TEMPLATES)
        custom_question = st.text_area(
            "自定义问题（填写后优先使用）",
            placeholder="例如：这篇论文的实验设置是否充分？",
            height=120,
        )
        question = custom_question.strip() or selected_question
        generate_clicked = st.button("检索并生成回答", type="primary", use_container_width=True)

    with right:
        st.subheader("当前问题")
        st.write(question)

    if not generate_clicked:
        return

    with st.spinner("正在检索相关片段..."):
        query_embedding = embedder.embed_query(question)
        results = vector_store.search(query_embedding, top_k=top_k)
        prompt = build_rag_prompt(question, results)

    with st.spinner("正在生成回答..."):
        client = OpenAICompatibleClient()
        try:
            response = client.generate(prompt)
        except Exception as exc:
            st.error(f"LLM API 调用失败：{exc}")
            st.warning("以下是完整 RAG Prompt，可手动复制到 ChatGPT、DeepSeek 或其他兼容模型中。")
            response = LLMResponse(content=prompt, prompt=prompt, used_api=False)

    if response.used_api:
        st.subheader("回答")
        st.markdown(response.content)
    else:
        st.subheader("完整 RAG Prompt")
        if not client.is_configured:
            st.warning("未检测到 LLM_API_KEY，已返回完整 Prompt。")
        st.code(response.content, language="markdown")

    render_retrieved_chunks(results)


if __name__ == "__main__":
    main()
