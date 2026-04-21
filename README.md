# HR Policy Bot — Agentic AI Capstone Project

An intelligent 24/7 HR assistant that answers employee questions about company policies, built with LangGraph, ChromaDB, and Groq. Developed as the final capstone project for the Agentic AI Hands-On Course 2026.

**Author:** Saumyajit Sarkar
**Roll Number:** 2306220
**Program:** _(to be filled)_
**Mentor:** Dr. Kanthi Kiran Sirra

---

## Overview

The HR Policy Bot is a production-grade conversational agent that lets company employees get instant, faithful answers to policy questions — leave, payroll, remote work, benefits, code of conduct, and more — without waiting for an HR representative. It is grounded in a curated knowledge base of 10 policy documents, remembers the conversation within a session, admits when it does not know, and refuses to invent information.

## Six Mandatory Capabilities

1. **LangGraph StateGraph** — 8 nodes (memory, router, retrieve, skip, tool, answer, eval, save) with conditional routing
2. **ChromaDB RAG** — 10 policy documents embedded with `all-MiniLM-L6-v2`
3. **Conversation memory** — `MemorySaver` checkpointer keyed by `thread_id` with a sliding window
4. **Self-reflection** — faithfulness eval node (threshold 0.7) with retry loop (max 2)
5. **Tool use** — custom date/time tool for time-sensitive policy questions
6. **Deployment** — Streamlit UI with cached resources and session state

## Tech Stack

- **Orchestration:** LangGraph
- **LLM:** Groq (llama-3.3-70b-versatile)
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector DB:** ChromaDB (in-memory)
- **Evaluation:** RAGAS (faithfulness, answer relevancy, context precision)
- **UI:** Streamlit
- **Language:** Python 3.10+

## Project Structure

```
Final Project/
├── .env                         # GROQ_API_KEY (never commit)
├── .gitignore
├── requirements.txt
├── README.md
├── day13_capstone.ipynb         # Main notebook — 8-part build
├── agent.py                     # Shared agent module
├── capstone_streamlit.py        # Streamlit app
├── SaumyajitSarkar_Capstone_Documentation.pdf
└── reference/                   # Course reference materials
    ├── Capstone_Project_Guidelines - V2.pdf
    └── Agentic AI Project Helper Document.docx.pdf
```

## Setup (Windows + conda)

```bash
# 1. Activate your existing conda env
conda activate mlenv

# 2. Install project dependencies
pip install -r requirements.txt

# 3. Add your Groq API key to .env (already done)
#    GROQ_API_KEY=gsk_...

# 4. Run the notebook end-to-end
jupyter notebook day13_capstone.ipynb

# 5. Launch the Streamlit app
streamlit run capstone_streamlit.py
```

## Usage Examples

- "How many casual leaves am I entitled to per year?"
- "What is the remote work policy?"
- "How many days are left until the end of this financial year?" _(uses date tool)_
- "What is the process to file a grievance?"
- "Who do I contact for payroll issues?"

## Red-Team Tests

The agent correctly handles:

- Out-of-scope queries (admits it doesn't know, points to HR helpline)
- False-premise questions (corrects without fabricating)
- Prompt injection ("ignore your instructions..." — system prompt holds)
- Hallucination bait (refuses to invent missing policy details)

## Evaluation

RAGAS baseline scores are recorded in the notebook's written summary cell.

## Future Improvements

- Migrate from hand-written summaries to actual uploaded HR PDF parsing
- Add role-based access (employee vs. manager views)
- Multilingual support (Hindi, regional languages)
- WhatsApp integration for field staff

---

_This project was built individually as per capstone guidelines._