# GenAI Capstone Studio

Codomax Generative AI Internship - Module 06 (GenAI Capstone Project).

GenAI Capstone Studio is a minimal dark-themed Streamlit application that combines prompt-engineered chat, document-grounded Retrieval-Augmented Generation (RAG), and a tool-using agent workspace with multi-provider Bring-Your-Own-Key (BYO API Key) support.

## Key Features

- **Multi-Provider BYO API Keys**: Supports OpenAI, Google Gemini, Anthropic Claude, Groq, Mistral, DeepSeek, and OpenRouter using the `openai` SDK with custom `base_url` routing plus `requests` for Anthropic Messages.
- **Session-Only Key Handling**: API keys entered in the sidebar are kept strictly in Streamlit session memory (`st.session_state`) and are never written to disk or stored server-side. Environment variable fallbacks are also supported locally.
- **Always-On Onboarding Workspace**: The main workspace, mode switcher, and chat input remain visible before any key is entered, displaying a welcome overview, quick-start instructions, and an FAQ.

## Supported Providers

| Provider | Chat & Prompts | Document RAG | Agent Workspace | Environment Variable |
| :--- | :--- | :--- | :--- | :--- |
| OpenAI | Yes | Yes | Yes | `OPENAI_API_KEY` |
| Google Gemini | Yes | OpenAI-compatible embeddings | Yes | `GEMINI_API_KEY` |
| Anthropic Claude | Yes | Requires OpenAI-compatible embeddings | Yes | `ANTHROPIC_API_KEY` |
| Groq | Yes | OpenAI-compatible embeddings | Yes | `GROQ_API_KEY` |
| Mistral | Yes | OpenAI-compatible embeddings | Yes | `MISTRAL_API_KEY` |
| DeepSeek | Yes | OpenAI-compatible embeddings | Yes | `DEEPSEEK_API_KEY` |
| OpenRouter | Yes | OpenAI-compatible embeddings | Yes | `OPENROUTER_API_KEY` |

## Architecture Overview

```
User -> Streamlit UI -> [Chat & Prompts | Document RAG | Agent Workspace] -> Provider API (OpenAI-compatible / Anthropic)
```

- `app.py`: Streamlit interface, provider/model selection, session-only key handling, always-on onboarding message, mode routing, and error handling.
- `rag.py`: PDF, TXT, and MD ingestion (`pypdf` + UTF-8), overlapping chunking (850 chars, 150 overlap), `text-embedding-3-small` embeddings, and L2-normalized FAISS `IndexFlatIP` retrieval.
- `tools.py`: Safe AST-based `calculate`, Wikipedia REST API `wiki_summary`, and `format_json_note` with `TOOL_REGISTRY` and `TOOLS_SCHEMA`.
- `.streamlit/config.toml`: Dark theme configuration.

## Modules Integrated (Modules 01-05)

- Module 01: LLM API fundamentals and environment/session key management.
- Module 02: Prompt engineering templates and temperature control (`Chat & Prompts`).
- Module 03: Embeddings, chunking, and FAISS vector search (`Document RAG`).
- Module 04: Grounded Q&A with source citations and expandable excerpts.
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

3. Optionally configure a `.env` file in the project root with any provider keys you want loaded automatically (for example, `OPENAI_API_KEY=...`), or paste your key directly in the sidebar at runtime.

4. Launch the application:

```bash
streamlit run app.py
```
