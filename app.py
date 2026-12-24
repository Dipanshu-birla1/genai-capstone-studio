from __future__ import annotations

import json
import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, OpenAIError, RateLimitError

from rag import build_index, load_uploaded_files, retrieve_top_k
from tools import TOOL_REGISTRY, TOOLS_SCHEMA

load_dotenv()

st.set_page_config(
    page_title="GenAI Capstone Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] { display: none; }
    div[data-testid="stToolbar"] { display: none; }
    footer { display: none; }
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PROVIDERS: dict[str, dict[str, Any]] = {
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "env_var": "OPENAI_API_KEY",
        "type": "openai",
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-pro"],
        "env_var": "GEMINI_API_KEY",
        "type": "openai",
    },
    "Anthropic Claude": {
        "base_url": "https://api.anthropic.com/v1/messages",
        "models": ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
        "env_var": "ANTHROPIC_API_KEY",
        "type": "anthropic",
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
        "env_var": "GROQ_API_KEY",
        "type": "openai",
    },
    "Mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "models": ["mistral-small-latest", "mistral-large-latest"],
        "env_var": "MISTRAL_API_KEY",
        "type": "openai",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "env_var": "DEEPSEEK_API_KEY",
        "type": "openai",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001",
        ],
        "env_var": "OPENROUTER_API_KEY",
        "type": "openai",
    },
}

PROMPT_TEMPLATES: dict[str, str] = {
    "General Assistant": "You are a concise, accurate, and helpful assistant.",
    "Code Reviewer": (
        "You are a senior software engineer. Review code for bugs, edge cases, "
        "readability, and maintainability. Give concrete, minimal fixes."
    ),
    "Research Summarizer": (
        "You are a research analyst. Summarize technical material clearly into "
        "key findings, methods, and limitations without inventing details."
    ),
    "Resume Polish": (
        "You are a technical career advisor. Improve resume bullets for clarity, "
        "measurable impact, and concise active phrasing."
    ),
}

DEFAULT_ONBOARDING_MESSAGE = """Welcome to **GenAI Capstone Studio** — a multi-provider workspace for testing prompts, grounded document retrieval, and tool-using agents.

- **Chat & Prompts**: Experiment with system prompt templates and temperature across seven LLM providers.
- **Document RAG**: Upload PDF, TXT, or Markdown files, index them in memory with FAISS, and ask grounded questions with source citations.
- **Agent Workspace**: Run a multi-step reasoning loop where the model can invoke local tools (calculator, Wikipedia summary, JSON formatter).

**Quick-Start Instructions**
1. Choose a **Provider** and **Model** in the sidebar.
2. Paste your **API Key** in the sidebar (or configure the matching environment variable locally).
3. Select a **Mode** and send your first message below.

**FAQ**
- *Is my API key stored?* No. Keys stay strictly in session memory (`st.session_state`) and are never written to disk or logged.
- *Which providers are supported for Chat vs. RAG and Agent modes?* All seven providers work in **Chat & Prompts**. **Document RAG** uses OpenAI-compatible embeddings (`text-embedding-3-small`), and **Agent Workspace** requires a provider/model that supports tool calling.
- *Where do I get an API key?* Generate one from your chosen provider's developer console (OpenAI, Google AI Studio, Anthropic, Groq, Mistral, DeepSeek, or OpenRouter)."""


def init_state() -> None:
    if "histories" not in st.session_state:
        st.session_state.histories = {
            "Chat & Prompts": [],
            "Document RAG": [],
            "Agent Workspace": [],
        }
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []


def get_openai_client(provider_name: str, api_key: str) -> OpenAI:
    cfg = PROVIDERS[provider_name]
    return OpenAI(api_key=api_key, base_url=cfg["base_url"])


def format_api_error(exc: Exception, provider_name: str) -> str:
    if isinstance(exc, AuthenticationError):
        return f"Authentication failed for {provider_name}. Please check your API key."
    if isinstance(exc, RateLimitError):
        return f"Rate limit reached for {provider_name}. Please wait a moment and try again."
    if isinstance(exc, APIConnectionError):
        return f"Could not connect to {provider_name}. Check your network connection."
    if isinstance(exc, APIStatusError):
        return f"{provider_name} API error ({exc.status_code}): {exc.message}"
    if isinstance(exc, OpenAIError):
        return f"{provider_name} SDK error: {exc}"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if code in (401, 403):
            return f"Authentication failed for {provider_name} (HTTP {code}). Please check your API key."
        if code == 429:
            return f"Rate limit reached for {provider_name} (HTTP 429). Please try again shortly."
        return f"{provider_name} HTTP error ({code}): {exc.response.text[:300]}"
    if isinstance(exc, requests.RequestException):
        return f"Network error while contacting {provider_name}: {exc}"
    return f"Unexpected error: {exc}"


def call_anthropic_messages(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.4,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 2048,
        "temperature": temperature,
        "system": system_prompt,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools

    resp = requests.post(
        PROVIDERS["Anthropic Claude"]["base_url"],
        headers=headers,
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def run_chat_turn(
    provider_name: str,
    api_key: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, str]],
    temperature: float,
) -> str:
    cfg = PROVIDERS[provider_name]
    if cfg["type"] == "anthropic":
        anthropic_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in history
            if m["role"] in ("user", "assistant")
        ]
        data = call_anthropic_messages(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            messages=anthropic_msgs,
            temperature=temperature,
        )
        parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip() or "(Empty response)"

    client = get_openai_client(provider_name, api_key)
    oai_msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for m in history:
        if m["role"] in ("user", "assistant"):
            oai_msgs.append({"role": m["role"], "content": m["content"]})

    response = client.chat.completions.create(
        model=model,
        messages=oai_msgs,
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip() or "(Empty response)"


def run_agent_turn(
    provider_name: str,
    api_key: str,
    model: str,
    user_query: str,
    max_steps: int,
) -> tuple[str, list[str]]:
    cfg = PROVIDERS[provider_name]
    trace: list[str] = []
    system_prompt = (
        "You are a careful assistant with access to local tools. "
        "Use tools when calculation, Wikipedia lookup, or JSON note formatting helps. "
        "Give a clear, concise final answer."
    )

    if cfg["type"] == "anthropic":
        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in TOOLS_SCHEMA
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_query}]
        for step in range(1, max_steps + 1):
            data = call_anthropic_messages(
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                temperature=0.2,
                tools=anthropic_tools,
            )
            content_blocks = data.get("content", [])
            tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                text_parts = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
                return ("\n".join(p for p in text_parts if p).strip() or "(Empty response)", trace)

            messages.append({"role": "assistant", "content": content_blocks})
            tool_results = []
            for tu in tool_uses:
                name = tu.get("name", "")
                args = tu.get("input", {}) or {}
                fn = TOOL_REGISTRY.get(name)
                if fn is None:
                    result = f"Unknown tool: {name}"
                else:
                    try:
                        result = str(fn(**args))
                    except Exception as tool_exc:
                        result = f"Tool error: {tool_exc}"
                trace.append(f"Step {step}: {name}({json.dumps(args)}) -> {result[:200]}")
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": result,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        return ("Reached max steps without a final answer.", trace)

    client = get_openai_client(provider_name, api_key)
    messages_oai: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages_oai,
            tools=TOOLS_SCHEMA,
            temperature=0.2,
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return ((msg.content or "").strip() or "(Empty response)", trace)

        messages_oai.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            fn = TOOL_REGISTRY.get(name)
            if fn is None:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = str(fn(**args))
                except Exception as tool_exc:
                    result = f"Tool error: {tool_exc}"
            trace.append(f"Step {step}: {name}({json.dumps(args)}) -> {result[:200]}")
            messages_oai.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return ("Reached max steps without a final answer.", trace)


init_state()

st.title("GenAI Capstone Studio")

with st.sidebar:
    st.subheader("Model & Key")
    provider_name = st.selectbox("Provider", list(PROVIDERS.keys()))
    provider_cfg = PROVIDERS[provider_name]
    model_name = st.selectbox("Model", provider_cfg["models"])

    api_key_input = st.text_input(
        "API Key",
        type="password",
        placeholder="Paste your provider API key",
    )
    api_key = (api_key_input or os.getenv(provider_cfg["env_var"], "")).strip()

    if api_key:
        st.caption(f"Using session key for {provider_name}.")
    else:
        st.caption(f"No key entered. Paste a {provider_name} key above to run requests.")

    st.divider()
    mode = st.radio(
        "Mode",
        ["Chat & Prompts", "Document RAG", "Agent Workspace"],
    )

    if mode == "Chat & Prompts":
        template_name = st.selectbox("Prompt Template", list(PROMPT_TEMPLATES.keys()))
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.4, step=0.1)
    elif mode == "Document RAG":
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or Markdown",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        top_k = st.slider("Top-K", min_value=1, max_value=8, value=4, step=1)
        if st.button("Index documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Upload at least one file before indexing.")
            elif not api_key:
                st.warning(f"Paste your {provider_name} API key above before indexing.")
            elif provider_cfg["type"] == "anthropic":
                st.warning("Document RAG indexing requires an OpenAI-compatible embeddings provider.")
            else:
                try:
                    with st.spinner("Indexing documents..."):
                        chunks = load_uploaded_files(uploaded_files)
                        if not chunks:
                            st.warning("No readable text found in the uploaded files.")
                        else:
                            emb_client = get_openai_client(provider_name, api_key)
                            st.session_state.vector_store = build_index(emb_client, chunks)
                            st.session_state.indexed_files = [f.name for f in uploaded_files]
                            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")
                except Exception as exc:
                    st.error(format_api_error(exc, provider_name))

        if st.session_state.indexed_files:
            st.caption("Indexed: " + ", ".join(st.session_state.indexed_files))
    else:
        max_steps = st.slider("Max steps", min_value=1, max_value=8, value=4, step=1)

    st.divider()
    if st.button("Clear", use_container_width=True):
        st.session_state.histories[mode] = []
        st.rerun()


history: list[dict[str, Any]] = st.session_state.histories[mode]

if not history:
    with st.chat_message("assistant"):
        st.markdown(DEFAULT_ONBOARDING_MESSAGE)
else:
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("details"):
                with st.expander("Details"):
                    for line in msg["details"]:
                        st.markdown(f"- {line}")

prompt = st.chat_input(f"Message {mode}...")

if prompt:
    if not api_key:
        st.warning(f"Please paste your {provider_name} API key in the sidebar to send a message.")
    else:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                if mode == "Chat & Prompts":
                    with st.spinner("Generating response..."):
                        reply = run_chat_turn(
                            provider_name=provider_name,
                            api_key=api_key,
                            model=model_name,
                            system_prompt=PROMPT_TEMPLATES[template_name],
                            history=history,
                            temperature=temperature,
                        )
                    st.markdown(reply)
                    history.append({"role": "assistant", "content": reply})

                elif mode == "Document RAG":
                    if st.session_state.vector_store is None:
                        warn_msg = "No documents indexed yet. Upload files and click Index documents in the sidebar."
                        st.warning(warn_msg)
                        history.append({"role": "assistant", "content": warn_msg})
                    elif provider_cfg["type"] == "anthropic":
                        warn_msg = "Document RAG retrieval requires an OpenAI-compatible embeddings provider."
                        st.warning(warn_msg)
                        history.append({"role": "assistant", "content": warn_msg})
                    else:
                        with st.spinner("Retrieving context and answering..."):
                            emb_client = get_openai_client(provider_name, api_key)
                            hits = retrieve_top_k(emb_client, st.session_state.vector_store, prompt, top_k=top_k)
                            context_blocks = [
                                f"[{chunk.source} | chunk {chunk.chunk_id} | score {score:.3f}]\n{chunk.text}"
                                for chunk, score in hits
                            ]
                            rag_system = (
                                "Answer the question using only the provided document excerpts. "
                                "Cite source filenames when relevant. If the answer is not in the excerpts, say so."
                            )
                            augmented_prompt = (
                                "Context excerpts:\n\n"
                                + "\n\n---\n\n".join(context_blocks)
                                + f"\n\nQuestion: {prompt}"
                            )
                            reply = run_chat_turn(
                                provider_name=provider_name,
                                api_key=api_key,
                                model=model_name,
                                system_prompt=rag_system,
                                history=[{"role": "user", "content": augmented_prompt}],
                                temperature=0.2,
                            )
                        citations = [
                            f"{chunk.source} (chunk {chunk.chunk_id}, score {score:.3f})"
                            for chunk, score in hits
                        ]
                        st.markdown(reply)
                        if citations:
                            with st.expander("Sources"):
                                for c in citations:
                                    st.markdown(f"- {c}")
                        history.append({"role": "assistant", "content": reply, "details": citations})

                else:
                    with st.spinner("Running agent..."):
                        reply, trace = run_agent_turn(
                            provider_name=provider_name,
                            api_key=api_key,
                            model=model_name,
                            user_query=prompt,
                            max_steps=max_steps,
                        )
                    st.markdown(reply)
                    if trace:
                        with st.expander("Tool trace"):
                            for item in trace:
                                st.markdown(f"- {item}")
                    history.append({"role": "assistant", "content": reply, "details": trace})

            except Exception as exc:
                err_msg = format_api_error(exc, provider_name)
                st.error(err_msg)
                history.append({"role": "assistant", "content": err_msg})
