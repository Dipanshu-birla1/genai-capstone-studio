# GenAI Capstone Studio

Codomax Generative AI Internship - Module 06 (GenAI Capstone Project).

GenAI Capstone Studio is a minimal dark-themed Streamlit application that combines prompt-engineered chat, document-grounded Retrieval-Augmented Generation (RAG), and a tool-using agent workspace powered by the OpenAI API.

## Architecture Overview

```
User -> Streamlit UI -> [Chat & Prompts | Document RAG | Agent Workspace] -> OpenAI API
```

- `app.py`: Streamlit interface, mode routing, session history, and OpenAI Chat Completions orchestration.
- `rag.py`: PDF, TXT, and MD ingestion (`pypdf` + UTF-8), overlapping chunking (850 chars, 150 overlap), `text-embedding-3-small` embeddings, and L2-normalized FAISS `IndexFlatIP` retrieval.
- `tools.py`: Safe AST-based `calculate`, Wikipedia REST API `wiki_summary`, and `format_json_note` with `TOOL_REGISTRY` and `TOOLS_SCHEMA`.
- `.streamlit/config.toml`: Dark theme configuration.

## Modules Integrated (Modules 01-05)

- Module 01: OpenAI API fundamentals and environment-based key management.
- Module 02: Prompt engineering templates and temperature control (`Chat & Prompts`).
- Module 03: Embeddings, chunking, and FAISS vector search (`Document RAG`).
- Module 04: Grounded Q&A with `[source, p.X]` citations and expandable source excerpts.
- Module 05: Function calling and multi-step tool execution (`Agent Workspace`).

## Setup (SSH Clone + VS Code)

1. Clone the repository over SSH and open it in VS Code:

```bash
git clone git@github.com:Dipanshu-birla1/genai-capstone-studio.git
cd genai-capstone-studio
code .
```

2. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Configure your `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

4. Run the application:

```bash
streamlit run app.py
```
