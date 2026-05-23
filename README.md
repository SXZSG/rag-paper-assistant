# rag-paper-assistant

基于 RAG 的科研论文智能问答与摘要生成系统。项目提供一个 Streamlit Web 原型，支持上传 PDF 论文，自动完成文本解析、文本切分、向量检索、RAG Prompt 构造，并调用 OpenAI-compatible LLM API 生成中文回答与摘要。

本项目仅用于本地学习、课程项目、作品集和简历展示，不包含任何真实投稿论文内容，也不会在代码中保存 API key。

## Demo / Results

首页与参数设置：

![Demo Home](assets/demo_home.png)

问答结果与引用片段展示：

![Demo Answer](assets/demo_answer.png)

## What It Does

系统支持完整的论文 RAG 问答流程：

- 使用 PyMuPDF 解析 PDF 论文文本，并保留页码信息。
- 根据可调节的 `chunk_size` 和 `overlap` 将论文切分为 chunks。
- 使用 `sentence-transformers/all-MiniLM-L6-v2` 生成文本 embedding。
- 使用 FAISS `IndexFlatIP` 构建本地向量索引并检索 top-k 相关片段。
- 基于检索片段构造中文 RAG Prompt，要求模型只根据证据回答。
- 调用 OpenAI-compatible API 生成回答；未配置 API key 时返回完整 Prompt，方便手动复制到 ChatGPT、DeepSeek 等模型。
- 在页面展示回答、引用片段、页码和相似度分数。

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- Sentence-Transformers
- FAISS
- OpenAI Python SDK
- python-dotenv

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure LLM API

复制示例环境变量文件：

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

在 `.env` 中填写 OpenAI-compatible API 配置：

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

如果不配置 `LLM_API_KEY`，应用仍可完成 PDF 解析、FAISS 检索和 RAG Prompt 构造，并在页面返回完整 Prompt。

### 3. Run Streamlit

```bash
streamlit run app.py
```

## Question Templates

- 这篇论文主要解决什么问题？
- 这篇论文的核心创新点是什么？
- 请总结这篇论文的方法流程。
- 这篇论文使用了哪些实验和评价指标？
- 这篇论文有哪些局限性？
- 请生成一份中文论文阅读笔记。

## Project Structure

```text
rag-paper-assistant/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── src/
│   ├── __init__.py
│   ├── pdf_loader.py
│   ├── text_splitter.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── prompt_template.py
│   └── llm_client.py
├── data/
│   └── .gitkeep
├── results/
│   └── demo_answer.md
└── assets/
    ├── .gitkeep
    ├── demo_home.png
    └── demo_answer.png
```

## Resume Description

可以在简历中写成：

> 基于 Python 实现科研论文 RAG 问答系统，支持 PDF 文本解析、chunk 切分、Sentence-Transformers embedding、FAISS 本地向量检索和 OpenAI-compatible LLM 回答生成；使用 Streamlit 搭建交互式 Web 应用，支持问题模板、自定义提问、引用片段与页码展示，并在未配置 API key 时返回完整 RAG Prompt 便于人工验证。

也可以拆成技术点：

- 使用 PyMuPDF 提取论文 PDF 文本，并保留页码元数据。
- 使用 Sentence-Transformers 生成文本向量，基于 FAISS `IndexFlatIP` 实现 top-k 语义检索。
- 设计中文 RAG Prompt，约束模型只根据检索证据回答，降低幻觉风险。
- 使用 Streamlit 实现论文上传、参数调节、问题模板、回答生成和引用展示。

## Limitations and Future Work

- 当前版本主要处理可复制文本的 PDF，扫描版 PDF 需要接入 OCR。
- 当前 chunking 使用轻量字符切分，后续可加入标题识别、段落结构和公式过滤。
- FAISS 索引保存在内存中，后续可支持索引落盘和多论文管理。
- 当前引用粒度为页码级，后续可支持段落级定位和高亮展示。

## Notes

- 不要提交真实论文 PDF，`.gitignore` 已忽略 `data/*.pdf`。
- 不要把真实 API key 写入代码或提交到 Git。
- 首次加载 Sentence-Transformers 模型可能需要联网下载模型权重。
