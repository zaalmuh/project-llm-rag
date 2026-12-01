# Research Paper Q&A with RAG

A Streamlit app that answers questions about research papers using retrieval-augmented generation (RAG). Upload PDFs, or pull papers from arXiv, and ask questions in natural language.

## How it works

1. **Ingest:** text is extracted from uploaded PDFs (PyPDF2) or fetched from arXiv (LangChain `ArxivQueryRun`).
2. **Chunk and embed:** text is split with `RecursiveCharacterTextSplitter` and embedded with `all-MiniLM-L6-v2` (sentence-transformers).
3. **Retrieve:** chunks are stored in ChromaDB, and the most relevant ones are retrieved for each question.
4. **Generate:** the question and retrieved context go to an LLM through LiteLLM. The provider is selectable: Gemini 1.5 Flash, Llama 3 70B (Groq), or Zephyr 7B (Hugging Face).

## Tech stack

Python, Streamlit, ChromaDB, sentence-transformers, LangChain, LiteLLM

## Run locally

```bash
git clone https://github.com/zaalmuh/project-llm-rag.git
cd project-llm-rag
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your own keys (never commit this file):

```toml
GEMINI_API_KEY = "..."
HUGGINGFACE_TOKEN = "..."
GROQ_API_KEY = "..."
```

Then start the app:

```bash
streamlit run app.py
```

## Notes

Built as a learning project for RAG pipelines. Answers depend on the chosen LLM and the quality of the retrieved context.
