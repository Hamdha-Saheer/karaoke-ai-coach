import shutil, subprocess, sys, pathlib
import numpy as np, librosa, soundfile as sf
from matplotlib.figure import Figure

SR, HOP = 22050, 1024
fold = lambda x: (x + 6) % 12 - 6          # wrap a semitone difference into [-6, 6)


# ---------- audio helpers ----------
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found. Windows: winget install Gyan.FFmpeg | Mac: brew install ffmpeg | "
                           "Linux: sudo apt install ffmpeg | or: pip install imageio-ffmpeg")

def clip_audio(src, dst, start=0.0, end=None):
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(start), "-i", src, "-vn"]
    if end is not None and end > start:
        cmd += ["-t", str(end - start)]
    r = subprocess.run(cmd + ["-c:a", "pcm_s16le", dst], capture_output=True, text=True)
    if r.returncode != 0 or not pathlib.Path(dst).exists():
        raise RuntimeError("ffmpeg could not read the audio file: " + r.stderr[-400:])
    return dst

def separate_vocals(path, outdir):
    """Demucs: keep only the singing voice (removes instruments)."""
    r = subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                        "-o", outdir, path], capture_output=True, text=True)
    vocal = pathlib.Path(outdir) / "htdemucs" / pathlib.Path(path).stem / "vocals.wav"
    if r.returncode != 0 or not vocal.exists():
        raise RuntimeError("Demucs failed: " + (r.stderr or r.stdout)[-600:])
    return str(vocal)

def duration(path):
    return sf.info(path).duration


# ---------- scoring ----------
def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    return y

def feats(y):
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
                            sr=SR, frame_length=2048, hop_length=HOP)
    midi = librosa.hz_to_midi(f0)                         # NaN where there is no voice
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP) + 1e-6
    rms = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0] + 1e-6)
    n = min(len(midi), chroma.shape[1], len(rms))
    return midi[:n], chroma[:, :n], rms[:n]

def align(co, cu):
    """DTW on chroma, trying all 12 key shifts so a cover in another key still aligns."""
    best = None
    for s in range(12):
        D, wp = librosa.sequence.dtw(X=co, Y=np.roll(cu, s, axis=0), metric="cosine")
        cost = D[-1, -1] / len(wp)
        if best is None or cost < best[0]:
            best = (cost, s, wp[::-1])
    return best

def grade(total):
    return ("Excellent" if total >= 90 else "Great" if total >= 80 else "Good" if total >= 65
            else "Keep practising" if total >= 50 else "Needs work (or the clips are different sections)")

def karaoke_score(orig_vocal, cover_vocal):
    mo, co, ro = feats(load(orig_vocal))
    mu, cu, ru = feats(load(cover_vocal))
    _, shift, wp = align(co, cu)
    io, iu = wp[:, 0], wp[:, 1]
    po, pu = mo[io], mu[iu]

    # 1) PITCH 60%: per frame where the artist sings, 1.0 if within 0.5 semitone, 0 beyond 2 semitones.
    #    The cover's key/octave offset is removed first, so a different key is NOT punished.
    vo = ~np.isnan(po)
    both = vo & ~np.isnan(pu)
    s = np.zeros(len(po))
    d = fold(pu[both] - po[both])
    off = float(np.median(d)) if both.any() else 0.0
    s[both] = np.clip((2.0 - np.abs(fold(d - off))) / 1.5, 0, 1)
    pitch = float(s[vo].mean()) if vo.any() else 0.0      # silent cover frames count as 0

    # 2) TIMING 25%: drift from a steady tempo relative to the original
    to, tu = io * HOP / SR, iu * HOP / SR
    if len(to) >= 3 and np.ptp(to) > 0:
        a, b = np.polyfit(to, tu, 1)
        timing = float(np.clip(1 - np.mean(np.abs(tu - (a * to + b))) / 0.5, 0, 1))
    else:
        a, timing = 1.0, 0.0

    # 3) DYNAMICS 15%: does loudness rise and fall like the original?
    c = np.corrcoef(ro[io], ru[iu])[0, 1]
    dyn = float(max(0.0, 0.0 if np.isnan(c) else c))

    total = 100 * (0.60 * pitch + 0.25 * timing + 0.15 * dyn)

    # pitch score per 10-second window (original time) so you can see WHERE you slipped
    timeline = []
    for w0 in np.arange(0, to.max() + 1e-6, 10.0):
        m = vo & (to >= w0) & (to < w0 + 10.0)
        if m.sum() >= 5:
            timeline.append({"from": int(w0), "to": int(min(w0 + 10.0, to.max())), "pitch": round(100 * float(s[m].mean()), 1)})

    adj = pu - off
    adj[both] = po[both] + fold(adj[both] - po[both])
    metrics = dict(total=round(total, 1), pitch=round(100 * pitch, 1), timing=round(100 * timing, 1),
                   dynamics=round(100 * dyn, 1), key_shift_semitones=round(off, 1),
                   tempo_ratio=round(float(a), 2), timeline=timeline)
    plot = dict(t=to.tolist(), orig=po.tolist(), cover=adj.tolist())
    return metrics, plot

def plot_fig(plot, total):
    fig = Figure(figsize=(11, 3.6))
    ax = fig.subplots()
    ax.plot(plot["t"], plot["orig"], label="Original artist", lw=2)
    ax.plot(plot["t"], plot["cover"], label="Cover (key-matched)", lw=1.5, alpha=.8)
    ax.set_xlabel("seconds"); ax.set_ylabel("MIDI note"); ax.legend(loc="upper right")
    ax.set_title(f"Pitch comparison  |  score {total}/100")
    fig.tight_layout()
    return fig
