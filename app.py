from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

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

MODES = ["Chat & Prompts", "Document RAG", "Agent Workspace"]


def get_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def init_state() -> None:
    if "histories" not in st.session_state:
        st.session_state.histories = {mode: [] for mode in MODES}
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []


def run_chat_mode(
    client: OpenAI,
    model: str,
    prompt: str,
    template_name: str,
    temperature: float,
) -> dict[str, Any]:
    history = st.session_state.histories["Chat & Prompts"]
    messages = [{"role": "system", "content": PROMPT_TEMPLATES[template_name]}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    reply = response.choices[0].message.content or ""
    return {"role": "assistant", "content": reply}


def run_rag_mode(
    client: OpenAI,
    model: str,
    prompt: str,
    top_k: int,
) -> dict[str, Any]:
    store = st.session_state.vector_store
    if store is None:
        return {
            "role": "assistant",
            "content": "Upload documents and click 'Index documents' in the sidebar first.",
            "sources": [],
        }

    retrieved = retrieve_top_k(client, store, prompt, top_k=top_k)
    if not retrieved:
        return {
            "role": "assistant",
            "content": "No relevant passages were found in the indexed documents.",
            "sources": [],
        }

    context_blocks = []
    sources_payload = []
    for chunk, score in retrieved:
        cite = f"[{chunk.source}, p.{chunk.page}]"
        context_blocks.append(f"{cite}\n{chunk.text}")
        sources_payload.append(
            {
                "source": chunk.source,
                "page": chunk.page,
                "score": round(score, 4),
                "text": chunk.text,
            }
        )

    system_msg = (
        "Answer the user question using only the provided document excerpts. "
        "Cite supporting facts inline using the exact format [source, p.X]. "
        "If the excerpts do not contain the answer, state that clearly."
    )
    user_msg = "Context:\n\n" + "\n\n---\n\n".join(context_blocks) + f"\n\nQuestion: {prompt}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    reply = response.choices[0].message.content or ""
    return {"role": "assistant", "content": reply, "sources": sources_payload}


def run_agent_mode(
    client: OpenAI,
    model: str,
    prompt: str,
    max_steps: int,
) -> dict[str, Any]:
    history = st.session_state.histories["Agent Workspace"]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a focused tool-using assistant. Use the available tools "
                "when math calculation, Wikipedia lookup, or structured JSON notes "
                "are helpful, then provide a clear final answer."
            ),
        }
    ]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": prompt})

    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.2,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return {
                "role": "assistant",
                "content": msg.content or "",
                "trace": trace,
            }

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        }
        messages.append(assistant_msg)

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args)
                fn = TOOL_REGISTRY.get(fn_name)
                if fn is None:
                    output = f"Unknown tool: {fn_name}"
                else:
                    output = fn(**parsed_args)
            except Exception as exc:
                output = f"Tool execution error: {exc}"

            trace.append(
                {
                    "step": step,
                    "tool": fn_name,
                    "arguments": raw_args,
                    "output": output,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )

    final_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
    )
    return {
        "role": "assistant",
        "content": final_resp.choices[0].message.content or "",
        "trace": trace,
    }


def main() -> None:
    init_state()
    st.title("GenAI Capstone Studio")

    client = get_client()

    with st.sidebar:
        mode = st.radio("Mode", MODES)
        model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"])

        template_name = "General Assistant"
        temperature = 0.7
        top_k = 4
        max_steps = 4

        if mode == "Chat & Prompts":
            template_name = st.selectbox("Prompt template", list(PROMPT_TEMPLATES.keys()))
            temperature = st.slider("Temperature", 0.0, 1.2, 0.7, 0.1)
        elif mode == "Document RAG":
            uploaded_files = st.file_uploader(
                "Upload documents",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
            )
            top_k = st.slider("Top-K", 2, 6, 4, 1)
            if st.button("Index documents", use_container_width=True):
                if client is None:
                    st.error("OPENAI_API_KEY is not set in the environment.")
                elif not uploaded_files:
                    st.warning("Select at least one PDF, TXT, or MD file.")
                else:
                    try:
                        with st.spinner("Indexing documents..."):
                            chunks = load_uploaded_files(uploaded_files)
                            st.session_state.vector_store = build_index(client, chunks)
                            st.session_state.indexed_files = [f.name for f in uploaded_files]
                        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")
                    except (ValueError, OpenAIError) as exc:
                        st.error(f"Indexing failed: {exc}")
            if st.session_state.indexed_files:
                st.caption("Indexed: " + ", ".join(st.session_state.indexed_files))
        elif mode == "Agent Workspace":
            max_steps = st.slider("Max steps", 1, 5, 4, 1)

        if st.button("Clear", use_container_width=True):
            st.session_state.histories[mode] = []
            if mode == "Document RAG":
                st.session_state.vector_store = None
                st.session_state.indexed_files = []
            st.rerun()

    if client is None:
        st.error("Missing OPENAI_API_KEY. Set it in a .env file or environment variable and restart.")

    for msg in st.session_state.histories[mode]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if mode == "Document RAG" and msg.get("sources"):
                with st.expander("Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"**[{src['source']}, p.{src['page']}]** (score: {src['score']})")
                        st.caption(src["text"])
            if mode == "Agent Workspace" and msg.get("trace"):
                with st.expander("Tool Trace"):
                    for item in msg["trace"]:
                        st.markdown(f"**Step {item['step']} - {item['tool']}**")
                        st.code(item["arguments"], language="json")
                        st.text(item["output"])

    user_prompt = st.chat_input(f"Message ({mode})...")
    if user_prompt:
        if client is None:
            st.error("Cannot send request without OPENAI_API_KEY.")
            return

        st.session_state.histories[mode].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Generating response..."):
                    if mode == "Chat & Prompts":
                        assistant_msg = run_chat_mode(
                            client, model, user_prompt, template_name, temperature
                        )
                    elif mode == "Document RAG":
                        assistant_msg = run_rag_mode(client, model, user_prompt, top_k)
                    else:
                        assistant_msg = run_agent_mode(client, model, user_prompt, max_steps)

                st.markdown(assistant_msg["content"])
                if mode == "Document RAG" and assistant_msg.get("sources"):
                    with st.expander("Sources"):
                        for src in assistant_msg["sources"]:
                            st.markdown(
                                f"**[{src['source']}, p.{src['page']}]** (score: {src['score']})"
                            )
                            st.caption(src["text"])
                if mode == "Agent Workspace" and assistant_msg.get("trace"):
                    with st.expander("Tool Trace"):
                        for item in assistant_msg["trace"]:
                            st.markdown(f"**Step {item['step']} - {item['tool']}**")
                            st.code(item["arguments"], language="json")
                            st.text(item["output"])

                st.session_state.histories[mode].append(assistant_msg)
            except OpenAIError as exc:
                st.error(f"OpenAI API error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()
