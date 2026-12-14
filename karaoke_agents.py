import os, pathlib
from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
import score_engine as eng

# -----------------------------
# LLM setup (local Ollama)
# -----------------------------
MODEL = os.environ.get("KARAOKE_MODEL", "llama3.2:3b")
llm = ChatOllama(model=MODEL, temperature=0.3)

def set_model(name):
    global llm, MODEL
    MODEL = name
    llm = ChatOllama(model=name, temperature=0.3)

# -----------------------------
# State schema
# -----------------------------
class KaraokeState(TypedDict, total=False):
    # inputs
    original_path: str
    cover_path: str
    cover_has_music: bool
    orig_start: float
    orig_end: float
    cover_start: float
    cover_end: float
    workdir: str
    # produced by the agents
    orig_vocal: str
    cover_vocal: str
    metrics: dict
    plot: dict
    original_output: str
    cover_output: str
    compare_output: str
    score_output: str
    coach_output: str
# -----------------------------
# Agent 1: Original Artist agent (no LLM, audio tools)
# -----------------------------
def original_agent(state):
    wd = pathlib.Path(state["workdir"]); wd.mkdir(parents=True, exist_ok=True)
    start, end = state.get("orig_start", 0), state.get("orig_end")
    clip = eng.clip_audio(state["original_path"], str(wd / "orig_clip.wav"), start, end)
    vocal = eng.separate_vocals(clip, str(wd / "sep_original"))
    return {
        "orig_vocal": vocal,
        "original_output": f"Original song: section {start}s to {end if end else 'end'}s clipped. "
                           f"Artist voice isolated ({eng.duration(vocal):.1f}s of audio).",
    }
# -----------------------------
# Agent 2: Our Singing / Cover agent (no LLM, audio tools)
# -----------------------------
def cover_agent(state):
    wd = pathlib.Path(state["workdir"]); wd.mkdir(parents=True, exist_ok=True)
    start, end = state.get("cover_start", 0), state.get("cover_end")
    clip = eng.clip_audio(state["cover_path"], str(wd / "cover_clip.wav"), start, end)
    if state.get("cover_has_music", True):
        vocal = eng.separate_vocals(clip, str(wd / "sep_cover"))
        how = "voice isolated from the cover's music"
    else:
        vocal, how = clip, "voice-only recording used as is"
    return {
        "cover_vocal": vocal,
        "cover_output": f"Cover: section {start}s to {end if end else 'end'}s clipped, {how} "
                        f"({eng.duration(vocal):.1f}s of audio).",
    }
# -----------------------------
# Agent 3: Comparison agent (pitch + timing + dynamics, DTW aligned)
# -----------------------------
def compare_agent(state):
    metrics, plot = eng.karaoke_score(state["orig_vocal"], state["cover_vocal"])
    weakest = min(metrics["timeline"], key=lambda w: w["pitch"]) if metrics["timeline"] else None
    text = (f"Pitch match {metrics['pitch']}% | Timing {metrics['timing']}% | Dynamics {metrics['dynamics']}%\n"
            f"Key difference vs artist: {metrics['key_shift_semitones']:+} semitones (a different key is not penalised)\n"
            f"Tempo ratio: {metrics['tempo_ratio']} (>1 = cover slower, <1 = faster)")
    if weakest and weakest["pitch"] < 85:
        text += f"\nWeakest section: {weakest['from']}s to {weakest['to']}s (pitch {weakest['pitch']}%)"
    return {"metrics": metrics, "plot": plot, "compare_output": text}
# -----------------------------
# Agent 4: Karaoke Score agent (the final /100 number)
# -----------------------------
def score_agent(state):
    m = state["metrics"]
    return {"score_output": f"KARAOKE SCORE: {m['total']} / 100  -  {eng.grade(m['total'])}"}
# -----------------------------
# Agent 5: Vocal Coach agent (LLM writes feedback from the measured numbers)
# -----------------------------
def coach_agent(state):
    m = state["metrics"]
    facts = {k: m[k] for k in ("total", "pitch", "timing", "dynamics", "key_shift_semitones", "tempo_ratio")}
    prompt = f"""
You are an encouraging vocal coach.

A singer performed a cover of a song. Measured results (out of 100):
{facts}

Weakest 10-second sections by pitch: {sorted(m['timeline'], key=lambda w: w['pitch'])[:3]}

Notes on the numbers:
- key_shift_semitones is how far the cover is from the original key. A different key is fine.
- tempo_ratio above 1 means slower than the artist, below 1 means faster.

Write:
1. A friendly 2-sentence summary.
2. One thing they did well.
3. Exactly 3 specific practice tips.

Use only the numbers above. Do not invent details about lyrics, tone or the song.
"""
    try:
        return {"coach_output": llm.invoke(prompt).content}
    except Exception as e:
        return {"coach_output": f"(Coach unavailable: {e}. Is Ollama running and the model pulled? "
                                f"Your score above is still valid.)"}
# -----------------------------
# Build LangGraph
# -----------------------------
def build_graph():
    builder = StateGraph(KaraokeState)
    builder.add_node("original", original_agent)
    builder.add_node("cover", cover_agent)
    builder.add_node("compare", compare_agent)
    builder.add_node("score", score_agent)
    builder.add_node("coach", coach_agent)

    builder.set_entry_point("original")
    builder.add_edge("original", "cover")
    builder.add_edge("cover", "compare")
    builder.add_edge("compare", "score")
    builder.add_edge("score", "coach")
    builder.add_edge("coach", END)
    return builder.compile()

NODE_ORDER = ["original", "cover", "compare", "score", "coach"]
