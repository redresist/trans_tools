#!/usr/bin/env python3
"""Add WORD/SEGMENT TIMESTAMPS to asr-edge (user complaint: wall of text unreadable).
Approach: sub-class EdgeASR.transcribe to also record (time_idx -> tokens) mapping.
1 frame = 80ms (meta). Build segments: split at >0.6s gaps in frame coverage.
Diarization: pyannote community-1 GPU (redrevival) or CPU (redsv) -> speaker per segment
by midpoint overlap. Output: [{"start","end","speaker","text"}]."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(BASE := os.path.dirname(os.path.abspath(__file__)), "model", "onnx"))
import onnxruntime as ort
import sentencepiece as spm
from edge_onnx import Frontend

class TimedASR:
    """Same decode as EdgeASR TDT but records token frame positions -> segments."""
    def __init__(self, d, threads=4):
        meta = self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.fe = Frontend(d, meta)
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(d, "tokenizer.model"))
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.enc = ort.InferenceSession(os.path.join(d, "encoder.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
        so1.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.dec = ort.InferenceSession(os.path.join(d, "decoder_joint.onnx"), sess_options=so1, providers=["CPUExecutionProvider"])
        self.blank = meta["blank_id"]; self.durations = meta["durations"]
        self.max_symbols = meta["max_symbols"]
        self.hop_s = meta["hop"] * meta["subsampling"] / meta["sample_rate"]  # 160*8/16000 = 0.08s per frame
        self.H = meta["pred_hidden"]; self.PL = meta["pred_layers"]

    def transcribe_timed(self, audio):
        feats = self.fe(audio)
        length = np.array([feats.shape[2]], dtype=np.int64)
        enc_out, enc_len = self.enc.run(None, {"audio_signal": feats, "length": length})
        T = int(enc_len[0])
        h = np.zeros((self.PL, 1, self.H), dtype=np.float32); c = np.zeros_like(h)
        tok = np.array([[self.blank]], dtype=np.int32); one = np.array([1], dtype=np.int32)
        tokens_with_frame = []   # (frame_idx, token_id)
        t = 0
        while t < T:
            f = enc_out[:, :, t:t+1]
            added = 0; skip = 1
            while added < self.max_symbols:
                logits, _, h2, c2 = self.dec.run(None, {"encoder_outputs": f, "targets": tok,
                    "target_length": one, "input_states_1": h, "input_states_2": c})
                v = logits[0, 0, 0]
                k = int(v[:-len(self.durations)].argmax())
                skip = self.durations[int(v[-len(self.durations):].argmax())]
                if k != self.blank:
                    tokens_with_frame.append((t, k))
                    h, c = h2, c2; tok = np.array([[k]], dtype=np.int32)
                elif skip == 0:
                    added = self.max_symbols; break
                added += 1
                t += skip
                if skip != 0:
                    break
            if added == self.max_symbols:
                t += 1
        return self._segments(tokens_with_frame)

    def _segments(self, toks, gap_frames=8):
        """group tokens into segments split at >gap_frames frame gaps (~0.64s)"""
        if not toks:
            return []
        segs, cur, prev_f = [], [], toks[0][0]
        for f_, k in toks:
            if f_ - prev_f > gap_frames and cur:
                segs.append(cur); cur = []
            cur.append((f_, k)); prev_f = f_
        if cur:
            segs.append(cur)
        out = []
        for seg in segs:
            f0, f1 = seg[0][0], seg[-1][0]
            text = self.sp.decode([k for _, k in seg])
            out.append({"start": round(f0 * self.hop_s, 2), "end": round((f1 + 1) * self.hop_s, 2), "text": text})
        return out

if __name__ == "__main__":
    import soundfile as sf
    a = TimedASR(os.path.join(BASE, "model", "onnx"), threads=4)
    x, sr = sf.read(os.path.join(BASE, "test_th.wav"), dtype="float32")
    segs = a.transcribe_timed(x)
    for s in segs:
        print(f"{s['start']:6.2f} - {s['end']:6.2f}  {s['text']}")
