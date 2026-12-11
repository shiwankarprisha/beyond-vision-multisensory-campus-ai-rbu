"""Step 10: Streamlit app.   Run from the BeyondVision folder:
    streamlit run lecture_system/app.py
"""
import json
import streamlit as st

import llm
import retrieve
from ask_question import answer_question
from config import CHUNK_DIR, TRANSCRIPT_DIR, VIDEO_DIR, fmt_time
from summarize import summarize_lecture

st.set_page_config(page_title="MIT Lecture Assistant", layout="wide")
st.title("MIT Lecture Understanding System")

lectures = sorted(p.stem.replace("_chunks", "") for p in CHUNK_DIR.glob("*_chunks.json"))
transcribed = sorted(p.stem for p in TRANSCRIPT_DIR.glob("*.json"))

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Lecture", ["All lectures"] + lectures)
    lecture = None if choice == "All lectures" else choice
    k = st.slider("Passages to retrieve", 3, 10, 5)
    st.caption(f"LLM provider: **{llm.provider()}**")
    if not llm.available():
        st.info("No LLM set: answers show the best matching lecture passages. "
                "Set LLM_PROVIDER (see llm.py) for written answers.")


def find_video(lecture_id):
    for p in VIDEO_DIR.rglob("*.mp4"):
        from config import lecture_id_from_video
        if lecture_id_from_video(p) == lecture_id:
            return p
    return None


def show_video_jump(chunks, key_prefix):
    """Render video player starting at whichever matching chunk timestamp the user picks."""
    if not chunks:
        return
    labels = [
        f"{c['lecture']}  {fmt_time(c['start'])} - {fmt_time(c['end'])} (score {c['score']:.2f})"
        for c in chunks
    ]
    selected_idx = st.selectbox(
        "Jump video to timestamp",
        range(len(chunks)),
        format_func=lambda i: labels[i],
        key=f"{key_prefix}_jump",
    )
    chosen = chunks[selected_idx]
    video = find_video(chosen["lecture"])
    if video:
        st.video(str(video), start_time=int(chosen["start"]))
        st.caption(f"Playing {chosen['lecture']} from {fmt_time(chosen['start'])}")
    for c in chunks:
        with st.expander(f"{c['lecture']}  {fmt_time(c['start'])} - {fmt_time(c['end'])}  "
                         f"(score {c['score']:.2f})"):
            st.write(c["text"])


tab_ask, tab_topic, tab_sum, tab_upload = st.tabs([
    "Ask a question",
    "Find topic timestamps",
    "Summary & transcripts",
    "Process a new video",
])

with tab_ask:
    if not retrieve.index_ready():
        st.warning("No vector index yet. Run `python lecture_system/create_embeddings.py` first.")
    else:
        question = st.text_input("Ask about the lecture", placeholder="What is a variable in Python?")
        if st.button("Get answer", type="primary") and question:
            with st.spinner("Searching the lecture and generating answer..."):
                answer, chunks = answer_question(question, k, lecture)
            st.session_state["ask_result"] = (answer, chunks)
        if "ask_result" in st.session_state:
            answer, chunks = st.session_state["ask_result"]
            st.markdown(answer)
            if chunks:
                st.subheader("Relevant timestamps")
                show_video_jump(chunks, "ask")

with tab_topic:
    if not retrieve.index_ready():
        st.warning("No vector index yet. Run `python lecture_system/create_embeddings.py` first.")
    else:
        topic = st.text_input("Topic to locate in lecture(s)", placeholder="e.g. strings, binary numbers, branching, loops")
        if st.button("Find timestamps", type="primary") and topic:
            with st.spinner("Searching lecture embeddings..."):
                matches = retrieve.retrieve(topic, k, lecture)
            st.session_state["topic_matches"] = (topic, matches)
        if "topic_matches" in st.session_state:
            searched_topic, matches = st.session_state["topic_matches"]
            if not matches:
                st.info(f"No matching segments found for '{searched_topic}'.")
            else:
                st.subheader(f"Timestamps where '{searched_topic}' was discussed")
                for c in matches:
                    st.markdown(f"- **{c['lecture']}** `{fmt_time(c['start'])} - {fmt_time(c['end'])}` (similarity `{c['score']:.2f}`)")
                show_video_jump(matches, "topic")

with tab_sum:
    options = [lecture] if lecture else transcribed
    if not options:
        st.info("No transcripts yet.")
    else:
        target = st.selectbox("Lecture", options) if not lecture else lecture
        force = st.checkbox("Regenerate summary")
        if st.button("Show / generate summary"):
            with st.spinner("Summarising... (long lectures take a few minutes on CPU)"):
                st.session_state["summary_md"] = (target, summarize_lecture(target, force))
        if "summary_md" in st.session_state and st.session_state["summary_md"][0] == target:
            st.markdown(st.session_state["summary_md"][1])
        t_path = TRANSCRIPT_DIR / f"{target}.json"
        if t_path.exists():
            with st.expander("View timestamped transcript"):
                data = json.loads(t_path.read_text(encoding="utf-8"))
                lines = [f"[{fmt_time(s['start'])} - {fmt_time(s['end'])}] {s['text'].strip()}" for s in data["segments"]]
                st.text_area("Timestamped transcript", "\n".join(lines), height=320)

with tab_upload:
    st.write("Upload a lecture video to extract audio, transcribe with Whisper, chunk, and index into FAISS.")
    up = st.file_uploader("Lecture video (.mp4)", type=["mp4"])
    if up is not None and st.button("Process video"):
        from pipeline import process_video
        save_dir = VIDEO_DIR / "uploads"
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / up.name
        path.write_bytes(up.getbuffer())
        with st.status("Processing...", expanded=True) as status:
            lecture_id = process_video(path, progress=st.write)
            status.update(label=f"Finished: {lecture_id}", state="complete")
        st.success("Done. Refresh the page to pick the new lecture in the sidebar.")
