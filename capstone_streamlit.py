"""
capstone_streamlit.py
---------------------
Streamlit front-end for the NovaTech HR Policy bot. All the graph logic
lives in agent.py; this file is only the chat UI + sidebar + a bit of
session-state bookkeeping.

Run it locally with:
    conda activate mlenv
    streamlit run capstone_streamlit.py

Ankit Kumar | Roll 23051409 | Day 13 Capstone
"""

import uuid
import streamlit as st

from agent import get_app, DOCUMENTS


# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NovaTech HR Policy Bot",
    page_icon="🏢",
    layout="wide",
)


# ─────────────────────────────────────────────────────────────
# Build the graph once per server process. The first call takes
# ~20s because sentence-transformers has to load the embedding
# model; after that every chat turn is fast.
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Warming up the agent (one-time, ~20s)...")
def load_agent():
    return get_app()


# ─────────────────────────────────────────────────────────────
# Session state — one random thread_id per browser session so
# different browser tabs have independent memories.
# ─────────────────────────────────────────────────────────────
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"

if "history" not in st.session_state:
    st.session_state.history = []   # (role, content, meta) per turn


# ─────────────────────────────────────────────────────────────
# Sidebar — info + controls
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🏢 NovaTech HR Bot")
    st.caption("Day 13 Capstone — Ankit Kumar (23051409)")

    st.markdown("### Architecture")
    st.markdown(
        "- **Graph:** LangGraph StateGraph (8 nodes)\n"
        "- **RAG:** ChromaDB + all-MiniLM-L6-v2\n"
        "- **Memory:** MemorySaver + thread_id\n"
        "- **Eval:** faithfulness self-reflection\n"
        "- **Tool:** date/time tool\n"
        "- **LLM:** Groq llama-3.3-70b-versatile"
    )

    st.markdown("### Knowledge Base")
    st.caption(f"{len(DOCUMENTS)} HR policy documents loaded")
    with st.expander("View document list"):
        for d in DOCUMENTS:
            st.markdown(f"- **{d['id']}** — {d['topic']}")

    st.markdown("### Session")
    st.code(st.session_state.thread_id, language=None)
    if st.button("🔄 Start new conversation", use_container_width=True):
        st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"
        st.session_state.history = []
        st.rerun()

    st.markdown("### Try asking:")
    st.caption(
        "• How many casual leaves do I get?\n\n"
        "• What's the remote work policy?\n\n"
        "• When is salary disbursed?\n\n"
        "• Is today a working day?\n\n"
        "• How do I report harassment?\n\n"
        "• Hi, my name is Ankit. How many SLs?\n\n"
        "• (then) What was my name again?"
    )


# ─────────────────────────────────────────────────────────────
# Main chat UI
# ─────────────────────────────────────────────────────────────
st.title("💬 NovaTech Solutions — HR Policy Assistant")
st.caption(
    "Ask me anything about leave, payroll, remote work, benefits, "
    "performance, grievances, onboarding, or IT security."
)

app = load_agent()

# Render past messages
for role, content, meta in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)
        if meta:
            with st.expander("🔍 Details (route · sources · faithfulness)"):
                st.write(meta)

# Input box
user_q = st.chat_input("Your question...")
if user_q:
    # Show user message
    with st.chat_message("user"):
        st.markdown(user_q)
    st.session_state.history.append(("user", user_q, None))

    # Run the agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = app.invoke(
                    {"question": user_q},
                    config={"configurable": {"thread_id": st.session_state.thread_id}},
                )
                answer = result.get("answer", "(no answer produced)")
                meta = {
                    "route":        result.get("route", "?"),
                    "sources":      result.get("sources", []),
                    "faithfulness": round(result.get("faithfulness", 0.0), 2),
                    "retries":      result.get("eval_retries", 0),
                    "employee":     result.get("employee_name", ""),
                }
            except Exception as e:
                answer = f"⚠️ Error: {type(e).__name__}: {e}"
                meta = {"error": str(e)}

        st.markdown(answer)
        with st.expander("🔍 Details (route · sources · faithfulness)"):
            st.write(meta)

    st.session_state.history.append(("assistant", answer, meta))
