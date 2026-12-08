#!/usr/bin/env python
"""CPU runtime for the small model line (OpenThai2.1 ASR Edge) on ONNX Runtime. No PyTorch, no NeMo:
numpy + onnxruntime + sentencepiece (+ soundfile to read files).

  python edge_onnx.py quantize <model dir>                          int8 weights (dynamic quantisation) next to the fp32 files
  python edge_onnx.py decode <model dir> <manifest.jsonl> <out.jsonl> [--head tdt|ctc] [--int8] [--threads 8] [--repeat 1]
  python edge_onnx.py file <model dir> <audio file> [...] [--head tdt|ctc] [--max-piece-s 300]
                                                                    print the text of each file; audio longer than
                                                                    --max-piece-s is cut at pauses and the texts joined
  python edge_onnx.py speed <model dir> <audio file> [--head tdt|ctc] [--threads 8]
                                                                    how fast this machine is: the file is transcribed
                                                                    once to warm up, then three times, fastest kept

<model dir> comes from export_onnx_edge.py. `decode` transcribes one clip at a time, in manifest order, and times
features + encoder + decoding of each clip (reading the file is not timed); with --repeat N a clip's fastest time counts.
Output lines: {"audio_filepath", "pred_text", "seconds"}: the format scripts/board_score.py reads.

Decoding is greedy and follows NeMo's GreedyTDTInfer step by step (token = arg-max of the token logits, jump = arg-max
of the duration logits, at most max_symbols tokens on one frame), so the text equals the PyTorch decode up to
floating-point ties. The CTC head needs one pass and no loop: faster, a little less accurate.
"""
import argparse, json, os, statistics, sys, time
import numpy as np


class Frontend:
    """NeMo's log-mel features (pre-emphasis, centred STFT with a Hann window, power, mel, log, per-feature normalisation)."""

    def __init__(self, d, meta):
        z = np.load(os.path.join(d, "frontend.npz"))
        self.fb = z["fb"].astype(np.float32)                       # [n_mels, n_fft/2 + 1]
        self.n_fft, self.hop, self.win = meta["n_fft"], meta["hop"], meta["win"]
        w = np.zeros(self.n_fft, dtype=np.float32)
        lp = (self.n_fft - self.win) // 2
        w[lp:lp + self.win] = z["window"]
        self.window = w
        self.preemph, self.guard, self.power = meta["preemph"], meta["log_guard"], meta["mag_power"]

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        n_frames = len(x) // self.hop + 1
        if self.preemph:
            x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        p = self.n_fft // 2
        x = np.pad(x, (p, p), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[::self.hop]
        spec = np.fft.rfft(frames * self.window, axis=1)           # [frames, n_fft/2 + 1]
        mag = spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2
        if self.power != 2.0:
            mag = np.sqrt(mag) ** self.power
        mel = np.log(mag @ self.fb.T + self.guard)[:n_frames]      # [frames, n_mels]
        mean = mel.mean(0, keepdims=True)
        std = np.sqrt(((mel - mean) ** 2).sum(0, keepdims=True) / max(len(mel) - 1, 1)) + 1e-5
        return ((mel - mean) / std).T[None].astype(np.float32)     # [1, n_mels, frames]


class EdgeASR:
    def __init__(self, d, head="tdt", int8=False, threads=8, suffix=""):
        import onnxruntime as ort, sentencepiece as spm
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.fe = Frontend(d, self.meta)
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(d, "tokenizer.model"))
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")     # idle worker threads must not compete with the frontend and the decoding loop
        sfx = f".{suffix}.onnx" if suffix else ".int8.onnx" if int8 else ".onnx"
        mk = lambda n: ort.InferenceSession(os.path.join(d, n + sfx), sess_options=so, providers=["CPUExecutionProvider"])
        self.head = head
        if head == "ctc":
            self.ctc = mk("ctc")
        else:
            self.enc = mk("encoder")
            so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1     # tiny graph, called once per token
            so1.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.dec = ort.InferenceSession(os.path.join(d, "decoder_joint" + sfx), sess_options=so1, providers=["CPUExecutionProvider"])
        self.blank = self.meta["blank_id"]; self.durations = self.meta["durations"]; self.max_symbols = self.meta["max_symbols"]

    def transcribe(self, audio):
        feats = self.fe(audio)
        length = np.array([feats.shape[2]], dtype=np.int64)
        if self.head == "ctc":
            ids = self.ctc.run(None, {"audio_signal": feats, "length": length})[0][0].argmax(-1)
            keep = ids[np.concatenate([[True], ids[1:] != ids[:-1]])]
            return self.sp.decode([int(i) for i in keep if i != self.blank])
        enc, enc_len = self.enc.run(None, {"audio_signal": feats, "length": length})          # [1, D, T]
        T = int(enc_len[0]); H = self.meta["pred_hidden"]; nd = len(self.durations)
        h = np.zeros((self.meta["pred_layers"], 1, H), dtype=np.float32); c = np.zeros_like(h)
        tok = np.array([[self.blank]], dtype=np.int32); one = np.array([1], dtype=np.int32)    # blank as the first input = a zero vector
        out, t = [], 0
        while t < T:
            f = enc[:, :, t:t + 1]
            added = 0; skip = 1
            while added < self.max_symbols:
                logits, _, h2, c2 = self.dec.run(None, {"encoder_outputs": f, "targets": tok, "target_length": one, "input_states_1": h, "input_states_2": c})
                v = logits[0, 0, 0]
                k = int(v[:-nd].argmax()); skip = self.durations[int(v[-nd:].argmax())]
                if k != self.blank:
                    out.append(k); h, c = h2, c2; tok = np.array([[k]], dtype=np.int32)
                elif skip == 0:
                    added = self.max_symbols; break         # blank that stays on the frame: NeMo repeats it max_symbols times, then moves on
                added += 1
                t += skip
                if skip != 0:
                    break
            if added == self.max_symbols:
                t += 1
        return self.sp.decode(out)


def split_at_pauses(x, sr=16000, max_s=300.0, min_s=None, pause_s=0.25):
    """Cut points (samples) so that every piece is at most max_s long. A cut falls in the middle of the longest pause of
    the allowed window (the last 40% of max_s after the previous cut), or at its quietest 0.2 s when it has no pause."""
    min_s = max_s * 0.6 if min_s is None else min_s
    hop, win = int(0.01 * sr), int(0.025 * sr)
    n = max(1 + (len(x) - win) // hop, 1)
    e = np.array([np.sqrt(np.mean(x[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(e + 1e-9)
    quiet = db < max(np.percentile(db, 10) + 8.0, np.percentile(db, 95) - 35.0)
    cuts, t0 = [], 0
    while (n - t0) * 0.01 > max_s:
        lo, hi = t0 + int(min_s * 100), t0 + int(max_s * 100)
        best, best_len, run = None, 0, 0
        for i in range(lo, hi):
            if quiet[i]:
                run += 1
                if run > best_len:
                    best_len, best = run, i - run // 2
            else:
                run = 0
        if best is None or best_len < int(pause_s * 100):
            sm = np.convolve(db[lo:hi], np.ones(20) / 20, mode="valid")
            best = lo + int(sm.argmin()) + 10
        cuts.append(best * hop); t0 = best
    return cuts


def transcribe_long(m, audio, max_piece_s=300.0):
    """Text of a recording of any length: pieces of at most max_piece_s seconds, cut at pauses, decoded one after another."""
    if len(audio) <= max_piece_s * 16000:
        return m.transcribe(audio)
    cuts = [0] + split_at_pauses(audio, 16000, max_s=max_piece_s) + [len(audio)]
    return " ".join(t for t in (m.transcribe(audio[a:b]) for a, b in zip(cuts, cuts[1:])) if t)


def _timed(m, x):
    t0 = time.perf_counter(); m.transcribe(x)
    return time.perf_counter() - t0


def read_audio(p):
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return x


def quantize(a):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    for n in ("encoder", "ctc", "decoder_joint"):
        src, dst = os.path.join(a.dir, n + ".onnx"), os.path.join(a.dir, n + ".int8.onnx")
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=a.ops.split(","))
        print(f"{n}: {os.path.getsize(src) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.1f} MB")


def decode(a):
    m = EdgeASR(a.dir, head=a.head, int8=a.int8, threads=a.threads, suffix=a.suffix)
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    audio = [read_audio(r["audio_filepath"]) for r in rows]
    for x in audio[:3]:
        m.transcribe(x)
    times, texts = [], []
    for x in audio:
        best = None
        for _ in range(a.repeat):
            t0 = time.perf_counter(); text = m.transcribe(x); dt = time.perf_counter() - t0
            best = dt if best is None or dt < best else best
        times.append(best); texts.append(text)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, t, s in zip(rows, texts, times):
            f.write(json.dumps(dict(audio_filepath=r["audio_filepath"], pred_text=t, seconds=round(s, 4)), ensure_ascii=False) + "\n")
    dur = sum(len(x) for x in audio) / 16000
    print(json.dumps(dict(dir=a.dir, head=a.head, int8=a.int8, suffix=a.suffix, threads=a.threads, clips=len(rows), audio_s=round(dur, 1), time_s=round(sum(times), 2),
                          x_real_time=round(dur / sum(times), 1), median_s_per_clip=round(statistics.median(times), 4),
                          p90_s_per_clip=round(sorted(times)[int(0.9 * len(times))], 4), empty=sum(1 for t in texts if not t.strip()))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize"); q.add_argument("dir"); q.add_argument("--ops", default="MatMul")
    d = sub.add_parser("decode"); d.add_argument("dir"); d.add_argument("manifest"); d.add_argument("out")
    d.add_argument("--head", default="tdt", choices=["tdt", "ctc"]); d.add_argument("--int8", action="store_true")
    d.add_argument("--threads", type=int, default=8); d.add_argument("--repeat", type=int, default=1)
    d.add_argument("--suffix", default="", help="use <name>.<suffix>.onnx (an experiment graph, e.g. s8)")
    f = sub.add_parser("file"); f.add_argument("dir"); f.add_argument("files", nargs="+")
    f.add_argument("--head", default="tdt", choices=["tdt", "ctc"]); f.add_argument("--int8", action="store_true"); f.add_argument("--threads", type=int, default=8)
    f.add_argument("--max-piece-s", type=float, default=300.0, help="longer audio is cut at pauses into pieces of at most this length")
    sp = sub.add_parser("speed"); sp.add_argument("dir"); sp.add_argument("file")
    sp.add_argument("--head", default="tdt", choices=["tdt", "ctc"]); sp.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "speed":
        import platform
        m = EdgeASR(a.dir, head=a.head, threads=a.threads)
        x = read_audio(a.file)[:16000 * 300]                       # at most the first 5 minutes
        m.transcribe(x)
        best = min(_timed(m, x) for _ in range(3))
        print(f"{len(x) / 16000:.1f} s of audio in {best:.2f} s = {len(x) / 16000 / best:.0f}x real time "
              f"({a.head.upper()} head, {a.threads} threads, CPU only, {platform.machine()} {platform.system()})")
    elif a.cmd == "quantize":
        quantize(a)
    elif a.cmd == "decode":
        decode(a)
    else:
        m = EdgeASR(a.dir, head=a.head, int8=a.int8, threads=a.threads)
        for p in a.files:
            print(p, "\t", transcribe_long(m, read_audio(p), a.max_piece_s))
