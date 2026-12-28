import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Adaptive Teaching Assistant", layout="wide")
st.title("Adaptive Teaching Assistant")
st.caption("Multi-agent teaching assistant with RAG grounding, Bloom's Taxonomy, and risk analytics")

if "risk_result" not in st.session_state:
    st.session_state.risk_result = None
if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar: PDF Ingestion & Risk Forecaster
with st.sidebar:
    st.header("1. Course Materials (RAG)")
    uploaded_pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Ingest PDFs", use_container_width=True):
        if not uploaded_pdfs:
            st.warning("Select at least one PDF first.")
        else:
            files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_pdfs]
            try:
                resp = requests.post(f"{API_URL}/ingest", files=files, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Indexed {data['total_indexed_chunks']} chunks from {len(data['uploaded_files'])} file(s).")
            except requests.RequestException as exc:
                st.error(f"Ingest failed: {exc}")

    st.divider()
    st.header("2. Student Risk Profile")
    attendance = st.slider("Attendance rate", 0.0, 1.0, 0.75, 0.05)
    quiz_avg = st.slider("Quiz average", 0.0, 100.0, 72.0, 1.0)
    assignment_comp = st.slider("Assignment completion", 0.0, 1.0, 0.75, 0.05)
    missed_sessions = st.number_input("Missed sessions", min_value=0, max_value=30, value=2, step=1)

    if st.button("Assess Risk", use_container_width=True):
        try:
            resp = requests.post(
                f"{API_URL}/risk",
                json={
                    "attendance_rate": attendance,
                    "quiz_avg": quiz_avg,
                    "assignment_completion": assignment_comp,
                    "missed_sessions": int(missed_sessions),
                },
                timeout=30,
            )
            resp.raise_for_status()
            st.session_state.risk_result = resp.json()
        except requests.RequestException as exc:
            st.error(f"Risk check failed: {exc}")

    risk_data = st.session_state.risk_result
    default_bloom = "understand"
    if risk_data:
        default_bloom = risk_data["recommended_bloom"]
        st.info(
            f"**Tier:** {risk_data['risk_tier'].upper()} "
            f"({risk_data['risk_probability']:.0%})  \n"
            f"**Recommended Bloom:** `{default_bloom}`"
        )

# Main Panel: Multi-Agent Workspace
col1, col2 = st.columns([1, 1])
with col1:
    mode = st.selectbox("Agent Mode", ["explain", "solve", "quiz", "ideagen"])
with col2:
    bloom_levels = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
    bloom_idx = bloom_levels.index(default_bloom) if default_bloom in bloom_levels else 1
    bloom_level = st.selectbox("Bloom's Level", bloom_levels, index=bloom_idx)

use_rag = st.checkbox("Ground with PDF RAG", value=True)

topic = st.text_area(
    "Topic, question, or assignment prompt",
    height=130,
    placeholder="e.g., Explain backpropagation with a concrete example and check for understanding.",
)

action_col, clear_col = st.columns([1, 1])
with action_col:
    generate_clicked = st.button("Generate", type="primary", use_container_width=True)
with clear_col:
    if st.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

if generate_clicked:
    if not topic.strip():
        st.warning("Enter a topic or question first.")
    else:
        try:
            with st.spinner("Generating response..."):
                resp = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "topic": topic.strip(),
                        "mode": mode,
                        "bloom_level": bloom_level,
                        "top_k": 4,
                        "use_rag": use_rag,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()

            st.session_state.history.insert(
                0,
                {
                    "topic": topic.strip(),
                    "mode": mode,
                    "bloom_level": bloom_level,
                    "use_rag": use_rag,
                    "data": data,
                },
            )
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")

for entry in st.session_state.history:
    data = entry["data"]
    st.divider()
    st.markdown(f"**{entry['mode'].upper()}** · Bloom: `{entry['bloom_level']}` · RAG: `{entry['use_rag']}`")
    st.markdown(f"> {entry['topic']}")
    st.markdown(data["answer"])
    st.caption(
        f"Model: `{data['model']}` | Fallback: `{data['fallback_used']}` | "
        f"Latency: `{data['latency_ms']:.1f} ms`"
    )
    if data.get("citations"):
        with st.expander("Retrieved PDF Citations"):
            for cite in data["citations"]:
                st.write(f"- **{cite['source']}**, p.{cite['page']} (score: {cite['score']})")
