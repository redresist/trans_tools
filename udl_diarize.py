#!/usr/bin/env python3
"""UDL diarize backend — per ~/udl/DIARIZE_CONTRACT.md
Usage: diarize.py <input_media> <output_txt>

Pipeline:
  1. ffmpeg extract 16k mono wav
  2. pyannote speaker-diarization-community-1 on GPU @ redrevival:8465 (fast, ~40x RT);
     falls back to local CPU if the GPU service is unreachable (~0.3-0.5x RT, slow)
  3. OpenThai ASR Edge timed decode (redsv local, per-segment text)
  4. write txt:  [SPEAKER 1] 00:00:03 - 00:00:11 text...
     + srt next to it when possible

Speaker labels are renumbered 1..N by first appearance."""
import json, os, sys, tempfile, subprocess, urllib.request

MEDIA = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = sys.argv[2] if len(sys.argv) > 2 else ""
DIAR_URL = "http://100.77.237.11:8465/diarize"   # pyannote GPU on redrevival

def fail(msg):
    print("diarize error:", msg, file=sys.stderr)
    sys.exit(1)

def _ts(sec):
    sec = max(0.0, sec)
    return f"{int(sec//3600):02d}:{int(sec%3600//60):02d}:{sec%60:04.1f}"

def _srt_ts(sec):
    sec = max(0.0, sec)
    return f"{int(sec//3600):02d}:{int(sec%3600//60):02d}:{sec%60:06.3f}".replace(".", ",")

def extract_wav(media):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    r = subprocess.run(["ffmpeg", "-y", "-i", media, "-vn", "-ar", "16000", "-ac", "1",
                        "-c:a", "pcm_s16le", tmp.name], capture_output=True, timeout=1800)
    if r.returncode != 0:
        fail("ffmpeg extract failed: " + r.stderr.decode()[-200:])
    return tmp.name

def diarize_segments(wav_path):
    """GPU service on redrevival first; local CPU pyannote fallback."""
    try:
        with open(wav_path, "rb") as fh:
            req = urllib.request.Request(DIAR_URL, data=fh.read(),
                                         headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            d = json.loads(r.read())
        return d.get("segments") or []
    except Exception as e:
        print("GPU diarize unreachable (%s) — CPU fallback (slow)" % str(e)[:80], file=sys.stderr)
        return _diarize_cpu(wav_path)

def _diarize_cpu(wav_path):
    os.environ.setdefault("HF_TOKEN", "")
    tok = ""
    tp = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.isfile(tp):
        tok = open(tp).read().strip()
    from pyannote.audio import Pipeline
    p = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=tok or None)
    r = p(wav_path)
    ann = r.speaker_diarization if hasattr(r, "speaker_diarization") else r
    return [{"start": round(t.start, 2), "end": round(t.end, 2), "speaker": lab}
            for t, _, lab in ann.itertracks(yield_label=True)]

def asr_segments(wav_path, diar_turns):
    """OpenThai ASR Edge timed decode; per diarization turn, transcribe that slice."""
    import numpy as np
    import soundfile as sf
    ASR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "openthai-asr", "model", "onnx")
    sys.path.insert(0, ASR_DIR)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "openthai-asr"))
    from timed_asr import TimedASR
    asr = TimedASR(ASR_DIR, threads=4)
    x, sr = sf.read(wav_path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    out = []
    for i, turn in enumerate(diar_turns, 1):
        a, b = int(turn["start"] * 16000), min(int(turn["end"] * 16000), len(x))
        if b - a < 1600:   # <0.1s: skip
            continue
        segs = asr.transcribe_timed(x[a:b])
        text = " ".join(s["text"] for s in segs).strip()
        if text:
            out.append({"speaker": turn.get("speaker", f"SPEAKER_{i}"),
                        "start": turn["start"], "end": turn["end"], "text": text})
        print("  [%d/%d] %s" % (i, len(diar_turns), turn.get("speaker")), file=sys.stderr)
    return out

def main():
    if not MEDIA or not OUT:
        fail("usage: diarize.py <input_media> <output_txt>")
    if not os.path.isfile(MEDIA):
        fail("input not found: " + MEDIA)
    print("extracting audio...", file=sys.stderr)
    wav = extract_wav(MEDIA)
    print("diarizing (GPU @ redrevival)...", file=sys.stderr)
    turns = diarize_segments(wav)
    if not turns:
        fail("no speech segments found")
    # renumber speakers 1..N by first appearance
    order = {}
    for t in turns:
        sp = t.get("speaker", "?")
        if sp not in order:
            order[sp] = len(order) + 1
    print("transcribing %d turns (openthai edge)..." % len(turns), file=sys.stderr)
    asr_turns = asr_segments(wav, turns)
    lines, srt = [], []
    for i, t in enumerate(asr_turns, 1):
        n = order.get(t["speaker"], 1)
        lines.append(f"SPEAKER {n} ({_ts(t['start'])}): {t['text']}")
        srt.append(f"{i}\n{_srt_ts(t['start'])} --> {_srt_ts(t['end'])}\n[SPEAKER {n}] {t['text']}\n")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    srt_path = os.path.splitext(OUT)[0] + ".srt"
    with open(srt_path, "w") as f:
        f.write("\n".join(srt) + "\n")
    os.unlink(wav)
    print("done: %d turns, %d speakers -> %s (+ .srt)" % (len(asr_turns), len(order), OUT), file=sys.stderr)

if __name__ == "__main__":
    main()
