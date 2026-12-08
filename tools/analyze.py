"""Compare a recorded session's counted touches against touch sounds in its audio.

Usage:  python tools/analyze.py recordings/dribble-XXXX.webm [recordings/dribble-XXXX.json | replay-log.json]

- Extracts the audio with ffmpeg, finds sharp "thump" onsets (likely ball touches).
- Loads the touch times from the log (the tablet's live log, or a PC replay log).
- Aligns the two (small unknown offset between video start and log start) and reports
  matches, misses (sound but no count) and extras (count but no sound).
"""
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16000


def load_audio(video: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), str(wav)], check=True)
        with wave.open(str(wav)) as w:
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data


def onsets(x: np.ndarray, min_gap_ms=90, k=6.0):
    # high-pass (first difference) to emphasise sharp impacts, then a 5 ms energy envelope
    hp = np.diff(x, prepend=0)
    hop = SR // 200
    n = len(hp) // hop
    env = np.sqrt((hp[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    # onset strength = rise of the envelope over the local background
    bg = np.convolve(env, np.ones(60) / 60, mode="same")   # ~300 ms background
    strength = env / (np.median(env) + 1e-9)
    rise = env - bg
    thr = k * np.median(np.abs(rise)) + 1e-9
    out, last = [], -1e9
    for i in range(1, n - 1):
        if rise[i] > thr and rise[i] >= rise[i - 1] and rise[i] >= rise[i + 1] and strength[i] > 2:
            t = i * 1000 / 200
            if t - last >= min_gap_ms:
                out.append((t, float(rise[i] / thr)))
                last = t
    return out


def match(a, b, tol=90):
    """greedy match of sorted times a (truth) to b (detected) within tol ms"""
    used, pairs = set(), []
    for ta in a:
        best, bd = None, tol + 1
        for j, tb in enumerate(b):
            if j in used:
                continue
            d = abs(ta - tb)
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((ta, b[best]))
    return pairs


def main():
    video = Path(sys.argv[1])
    log_path = Path(sys.argv[2]) if len(sys.argv) > 2 else video.with_suffix(".json")
    log = json.loads(log_path.read_text())
    counted = [t[0] for t in log["touches"]]
    snd = onsets(load_audio(video))
    snd_t = [t for t, _ in snd]

    # find the offset (log time -> video time) that best lines the two up
    best = (0, -1e9)
    for off in range(-400, 401, 5):
        pr = match(snd_t, [c + off for c in counted])
        score = len(pr) - (np.mean([abs(a - b) for a, b in pr]) / 1000 if pr else 0)   # most matches, then tightest fit
        if score > best[1]:
            best = (off, score)
    off = best[0]
    pairs = match(snd_t, [c + off for c in counted])
    matched_c = {p[1] for p in pairs}
    matched_s = {p[0] for p in pairs}

    print(f"log: {log_path.name}   source={log.get('source')}   settings={log.get('settings')}")
    print(f"actual (you entered): {log.get('actual')}   counted: {len(counted)}   sound onsets: {len(snd_t)}   notes: {log.get('notes')!r}")
    print(f"alignment offset: {off} ms   matched: {len(pairs)}   missed (sound, no count): {len(snd_t) - len(pairs)}   extra (count, no sound): {len(counted) - len(pairs)}")
    frames = log.get("frames", [])
    if frames:
        ts = [f[0] for f in frames]
        dur = (ts[-1] - ts[0]) / 1000 or 1
        locked = sum(1 for f in frames if f[1] == 2)
        print(f"frames: {len(frames)}  ~{len(frames) / dur:.1f} fps  locked {100 * locked / len(frames):.0f}%  "
              f"avg proc {np.mean([f[6] for f in frames]):.1f} ms  skipped {sum(f[7] or 0 for f in frames)}")
    print("\n  time(s)   sound   counted")
    events = sorted([(t, "S") for t in snd_t] + [(c + off, "C") for c in counted])
    for t, kind in events:
        if kind == "S":
            print(f"  {t / 1000:7.2f}   {'*':>5}   {'ok' if t in matched_s else '  MISSED'}")
        elif t not in matched_c:
            print(f"  {t / 1000:7.2f}   {'':>5}   EXTRA")


if __name__ == "__main__":
    main()
