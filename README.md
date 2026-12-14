# karaoke-score-agents

Upload the **original artist's song** and **your cover**. A LangGraph pipeline isolates both voices, compares them, and gives a **karaoke score out of 100** with a pitch graph and coaching tips from a local LLM (Ollama). It works for any artist and language, because it compares the audio itself.

## How it works

```mermaid
flowchart LR
    A1[Original agent] --> A2[Cover agent] --> A3[Compare agent] --> A4[Score agent] --> A5[Coach agent]
```

| Agent | Job | LLM? |
|---|---|---|
| Original | Clip the section, isolate the artist's voice (Demucs) | No |
| Cover | Same for your cover | No |
| Compare | Pitch, timing and dynamics, aligned with DTW | No |
| Score | Final score out of 100 | No |
| Coach | Feedback from the measured numbers | Yes |

**Score** = 100 x (0.60 x pitch + 0.25 x timing + 0.15 x dynamics). A different key or a slightly different tempo is not penalised.

## Example

<table>
  <tr>
    <td align="center"><b>Same song vs itself</b><br>(sanity check, about 99)</td>
    <td align="center"><b>A cover vs the original</b></td>
  </tr>
  <tr>
    <td><img src="images/same-song-score.png" alt="Same song scored against itself" width="100%"></td>
    <td><img src="images/blue-score.png" alt="Cover scored against the original" width="100%"></td>
  </tr>
</table>

## Run

Needs Python 3.10+, [Ollama](https://ollama.com) and ffmpeg.

```bash
git clone https://github.com/<your-username>/karaoke-score-agents.git
cd karaoke-score-agents
pip install -r requirements.txt
ollama pull llama3.2:3b
streamlit run app.py --server.maxUploadSize 1000
```

Upload both files (audio or video, including mpeg), set the **same section** of each song, and press **Compare and Score**. You can also run `Karaoke_Multi_Agent_LLM.ipynb` step by step, or in Google Colab (the last cell prints a public link; the IP it shows first is the page password).

## Limits

- Timing is the least reliable part: a pause or missing section can lower it even when the notes match.
- It scores melody, timing and loudness, not tone or lyrics.
- Only upload audio you have the right to use.

## License

Add a `LICENSE` file (MIT is common).
