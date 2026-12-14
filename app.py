import tempfile, pathlib
import pandas as pd
import streamlit as st
import karaoke_agents as ka
import score_engine as eng

st.set_page_config(page_title="Karaoke Score Studio", layout="wide")
st.title("🎤 Karaoke Score Studio")
st.caption("Upload the original artist's song and your cover. Agents isolate both voices, compare them, and give a score out of 100.")

@st.cache_resource
def get_graph():
    return ka.build_graph()

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Ollama model (coach)", value=ka.MODEL)
    if model != ka.MODEL:
        ka.set_model(model)
    st.markdown("Pick the **same section** of both songs. Shorter sections run much faster (Demucs is heavy on CPU).")

c1, c2 = st.columns(2)
with c1:
    st.subheader("1. Original artist song")
    orig_file = st.file_uploader("Upload original (audio or video: mp3, wav, mpeg, mp4...)", type=["mp3", "wav", "m4a", "flac", "ogg", "mpeg", "mpg", "mp4", "webm", "mkv", "mov"], key="orig")
    o_start = st.number_input("Original: start (seconds)", 0, 3600, 0, key="os")
    o_end = st.number_input("Original: end (seconds)", 1, 3600, 90, key="oe")
with c2:
    st.subheader("2. Your cover song")
    cover_file = st.file_uploader("Upload cover (audio or video: mp3, wav, mpeg, mp4...)", type=["mp3", "wav", "m4a", "flac", "ogg", "mpeg", "mpg", "mp4", "webm", "mkv", "mov"], key="cover")
    has_music = st.checkbox("Cover contains music / backing track (YouTube-style cover)", value=True)
    c_start = st.number_input("Cover: start (seconds)", 0, 3600, 0, key="cs")
    c_end = st.number_input("Cover: end (seconds)", 1, 3600, 90, key="ce")

ready = orig_file is not None and cover_file is not None and o_end > o_start and c_end > c_start
if st.button("🚀 Compare and Score", disabled=not ready):
    work = pathlib.Path(tempfile.mkdtemp(prefix="karaoke_"))
    o_path = work / ("original" + pathlib.Path(orig_file.name).suffix)
    c_path = work / ("cover" + pathlib.Path(cover_file.name).suffix)
    o_path.write_bytes(orig_file.getvalue())
    c_path.write_bytes(cover_file.getvalue())

    graph = get_graph()
    progress, status = st.progress(0), st.empty()
    result = {}
    try:
        init = {"original_path": str(o_path), "cover_path": str(c_path), "cover_has_music": has_music,
                "orig_start": o_start, "orig_end": o_end, "cover_start": c_start, "cover_end": c_end,
                "workdir": str(work / "run")}
        for i, step in enumerate(graph.stream(init)):
            node = list(step.keys())[0]
            result.update(step[node])
            status.text(f"Finished: {node.upper()} agent")
            progress.progress((i + 1) / len(ka.NODE_ORDER))
        st.session_state["result"] = result
    except Exception as e:
        st.error(f"Something went wrong: {e}")
    status.empty(); progress.empty()

result = st.session_state.get("result")
if result:
    m = result["metrics"]
    st.success("✅ Analysis complete")
    top = st.columns([2, 1, 1, 1])
    top[0].metric("🎯 KARAOKE SCORE", f"{m['total']} / 100", eng.grade(m["total"]))
    top[1].metric("Pitch (60%)", f"{m['pitch']}%")
    top[2].metric("Timing (25%)", f"{m['timing']}%")
    top[3].metric("Dynamics (15%)", f"{m['dynamics']}%")
    st.progress(min(1.0, m["total"] / 100))

    st.pyplot(eng.plot_fig(result["plot"], m["total"]))

    if m["timeline"]:
        st.subheader("Where you slipped (pitch per 10 seconds)")
        df = pd.DataFrame(m["timeline"])
        df["section"] = df["from"].astype(str) + "-" + df["to"].astype(str) + "s"
        st.bar_chart(df.set_index("section")["pitch"])

    a, b = st.columns(2)
    with a:
        st.markdown("**Original artist voice**"); st.audio(result["orig_vocal"])
    with b:
        st.markdown("**Cover voice**"); st.audio(result["cover_vocal"])
    st.caption("Play both. If either is mostly noise or instruments, the score is not reliable.")

    st.subheader("🎙️ Vocal Coach")
    st.info(result["coach_output"])

    with st.expander("Agent reports"):
        for key, title in [("original_output", "Original agent"), ("cover_output", "Cover agent"),
                           ("compare_output", "Comparison agent"), ("score_output", "Score agent")]:
            st.markdown(f"**{title}**"); st.text(result.get(key, ""))
