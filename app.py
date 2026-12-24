from __future__ import annotations

import json
import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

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

    html, body, .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        overflow-x: hidden;
    }

    .block-container {
        max-width: 1080px;
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        margin: 0 auto;
    }

    section[data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #E2E8F0;
    }

    .studio-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }

    .studio-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
    }

    .studio-subtitle {
        font-size: 0.95rem;
        color: #475569;
        margin: 0;
    }

    .status-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }

    .status-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }

    .status-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }

    .status-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F172A;
        word-break: break-word;
    }

    div[data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }

    div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }

    .stButton > button {
        border-radius: 6px;
        border: 1px solid #E2E8F0;
        font-weight: 500;
        box-shadow: none;
    }

    .stButton > button[kind="primary"] {
        background-color: #0284C7;
        border-color: #0284C7;
        color: #FFFFFF;
    }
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
        "help": "Standard OpenAI API key (sk-...).",
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-pro"],
        "env_var": "GEMINI_API_KEY",
        "type": "openai",
        "help": "Free-tier key from Google AI Studio.",
    },
    "Anthropic Claude": {
        "base_url": "https://api.anthropic.com/v1/messages",
        "models": ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
        "env_var": "ANTHROPIC_API_KEY",
        "type": "anthropic",
        "help": "Anthropic Console API key (sk-ant-...).",
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
        "env_var": "GROQ_API_KEY",
        "type": "openai",
        "help": "Fast free-tier inference key from GroqCloud.",
    },
    "Mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "models": ["mistral-small-latest", "mistral-large-latest"],
        "env_var": "MISTRAL_API_KEY",
        "type": "openai",
        "help": "Mistral La Plateforme API key.",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "env_var": "DEEPSEEK_API_KEY",
        "type": "openai",
        "help": "DeepSeek API key.",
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
        "help": "Single key for multiple models via OpenRouter.",
    },
}

PROMPT_TEMPLATES = {
    "General Assistant": "You are a helpful, concise, and accurate AI assistant.",
    "Code Reviewer": "You are a senior software engineer. Review code for bugs, security issues, and clarity.",
    "Research Summarizer": "Summarize complex topics into structured bullet points with key takeaways.",
    "Resume Polish": "Improve clarity, action verbs, and measurable impact in resume bullet points.",
}


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_chunks" not in st.session_state:
        st.session_state.rag_chunks = []
    if "rag_index" not in st.session_state:
        st.session_state.rag_index = None


def get_openai_client(provider_name: str, api_key: str) -> OpenAI:
    cfg = PROVIDERS[provider_name]
    return OpenAI(api_key=api_key, base_url=cfg["base_url"])


def call_anthropic_messages(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    temperature: float,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 1024,
        "temperature": temperature,
        "system": system_prompt,
        "messages": messages,
    }
    if tools:
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]
    resp = requests.post(
        PROVIDERS["Anthropic Claude"]["base_url"],
        headers=headers,
        json=payload,
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Anthropic API error ({resp.status_code}): {resp.text}")
    return resp.json()


def format_api_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "Authentication failed. Please check your API key."
    if isinstance(exc, RateLimitError):
        return "Rate limit or quota exceeded. Try again shortly or switch providers."
    if isinstance(exc, APIConnectionError):
        return "Network error connecting to the provider API."
    if isinstance(exc, APIStatusError):
        return f"Provider returned HTTP {exc.status_code}: {exc.message}"
    if isinstance(exc, OpenAIError):
        return f"Provider error: {exc}"
    return str(exc)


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
        anth_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in history
            if m["role"] in ("user", "assistant")
        ]
        data = call_anthropic_messages(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            messages=anth_msgs,
            temperature=temperature,
        )
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "\n".join(parts).strip() or "(Empty response)"

    client = get_openai_client(provider_name, api_key)
    msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m["role"] in ("user", "assistant")
    ]
    response = client.chat.completions.create(
        model=model,
        messages=msgs,
        temperature=temperature,
    )
    return response.choices[0].message.content or "(Empty response)"


def run_agent_turn(
    provider_name: str,
    api_key: str,
    model: str,
    user_query: str,
    max_steps: int,
) -> tuple[str, list[dict[str, Any]]]:
    cfg = PROVIDERS[provider_name]
    system_prompt = (
        "You are an intelligent tool-using agent. Use available tools when helpful "
        "to compute results, read time, or look up facts before answering clearly."
    )
    trace: list[dict[str, Any]] = []

    if cfg["type"] == "anthropic":
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_query}]
        for _ in range(max_steps):
            data = call_anthropic_messages(
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                temperature=0.2,
                tools=TOOLS_SCHEMA,
            )
            content_blocks = data.get("content", [])
            tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                text_parts = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
                return "\n".join(text_parts).strip() or "(Empty response)", trace

            messages.append({"role": "assistant", "content": content_blocks})
            tool_results = []
            for tu in tool_uses:
                fn_name = tu["name"]
                fn_args = tu.get("input", {})
                fn = TOOL_REGISTRY.get(fn_name)
                result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                trace.append({"tool": fn_name, "args": fn_args, "result": result})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": str(result),
                    }
                )
            messages.append({"role": "user", "content": tool_results})
        return "Reached max agent steps before completing.", trace

    client = get_openai_client(provider_name, api_key)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]
    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            temperature=0.2,
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return msg.content or "(Empty response)", trace

        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                fn_args = {}
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
            trace.append({"tool": fn_name, "args": fn_args, "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                }
            )
    return "Reached max agent steps before completing.", trace


init_state()

with st.sidebar:
    st.subheader("Provider & Model")
    provider_name = st.selectbox("Provider", list(PROVIDERS.keys()))
    provider_cfg = PROVIDERS[provider_name]
    model_name = st.selectbox("Model", provider_cfg["models"])

    env_key = os.getenv(provider_cfg["env_var"], "")
    api_key = st.text_input(
        f"{provider_name} API Key",
        value=env_key,
        type="password",
        help=provider_cfg["help"],
    )

    st.divider()
    st.subheader("Workspace Mode")
    mode = st.radio(
        "Select Mode",
        ["Chat", "Document RAG", "Agent Workspace"],
        label_visibility="collapsed",
    )

    st.divider()
    if mode == "Chat":
        template_name = st.selectbox("Prompt Template", list(PROMPT_TEMPLATES.keys()))
        system_prompt = st.text_area(
            "System Prompt",
            value=PROMPT_TEMPLATES[template_name],
            height=90,
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    elif mode == "Document RAG":
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        top_k = st.slider("Top-K Chunks", 1, 8, 4)
        if st.button("Build Document Index", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.warning("Upload at least one PDF, TXT, or MD file first.")
            else:
                with st.spinner("Indexing documents..."):
                    chunks = load_uploaded_files(uploaded_files)
                    index = build_index(chunks)
                    st.session_state.rag_chunks = chunks
                    st.session_state.rag_index = index
                st.success(f"Indexed {len(chunks)} chunks.")
    else:
        max_steps = st.slider("Max Agent Steps", 1, 8, 4)
        with st.expander("Available Tools", expanded=False):
            for t in TOOLS_SCHEMA:
                st.markdown(f"**{t['function']['name']}**: {t['function']['description']}")

    st.divider()
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    """
    <div class="studio-header">
        <h1 class="studio-title">GenAI Capstone Studio</h1>
        <p class="studio-subtitle">Multi-provider AI workspace for chat, document RAG, and tool-using agents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="status-grid">
        <div class="status-card">
            <div class="status-label">Provider</div>
            <div class="status-value">{provider_name}</div>
        </div>
        <div class="status-card">
            <div class="status-label">Model</div>
            <div class="status-value">{model_name}</div>
        </div>
        <div class="status-card">
            <div class="status-label">Mode</div>
            <div class="status-value">{mode}</div>
        </div>
        <div class="status-card">
            <div class="status-label">Indexed Chunks</div>
            <div class="status-value">{len(st.session_state.rag_chunks)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved Sources", expanded=False):
                for idx, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Source {idx} ({src['source']}):** {src['text']}")
        if msg.get("trace"):
            with st.expander("Tool Execution Trace", expanded=False):
                for step in msg["trace"]:
                    st.markdown(f"**{step['tool']}**(`{step['args']}`) -> `{step['result']}`")

prompt = st.chat_input(f"Ask in {mode} mode...")
if prompt:
    if not api_key:
        st.error(f"Please enter your {provider_name} API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            try:
                if mode == "Chat":
                    reply = run_chat_turn(
                        provider_name=provider_name,
                        api_key=api_key,
                        model=model_name,
                        system_prompt=system_prompt,
                        history=st.session_state.messages,
                        temperature=temperature,
                    )
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})

                elif mode == "Document RAG":
                    if st.session_state.rag_index is None or not st.session_state.rag_chunks:
                        st.warning("Please upload documents and build the index in the sidebar first.")
                        st.stop()

                    retrieved = retrieve_top_k(
                        query=prompt,
                        chunks=st.session_state.rag_chunks,
                        index=st.session_state.rag_index,
                        k=top_k,
                    )
                    context_block = "\n\n".join(
                        f"[{r['source']}] {r['text']}" for r in retrieved
                    )
                    rag_system = (
                        "Answer the user question using ONLY the provided document context. "
                        "If the answer is not in the context, state that clearly."
                    )
                    rag_history = [
                        {
                            "role": "user",
                            "content": f"Context:\n{context_block}\n\nQuestion: {prompt}",
                        }
                    ]
                    reply = run_chat_turn(
                        provider_name=provider_name,
                        api_key=api_key,
                        model=model_name,
                        system_prompt=rag_system,
                        history=rag_history,
                        temperature=0.2,
                    )
                    st.markdown(reply)
                    with st.expander("Retrieved Sources", expanded=False):
                        for idx, src in enumerate(retrieved, start=1):
                            st.markdown(f"**Source {idx} ({src['source']}):** {src['text']}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": reply, "sources": retrieved}
                    )

                else:
                    reply, trace = run_agent_turn(
                        provider_name=provider_name,
                        api_key=api_key,
                        model=model_name,
                        user_query=prompt,
                        max_steps=max_steps,
                    )
                    st.markdown(reply)
                    if trace:
                        with st.expander("Tool Execution Trace", expanded=False):
                            for step in trace:
                                st.markdown(
                                    f"**{step['tool']}**(`{step['args']}`) -> `{step['result']}`"
                                )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": reply, "trace": trace}
                    )
            except Exception as exc:
                st.error(format_api_error(exc))
