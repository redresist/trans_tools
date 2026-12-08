# trans_tools — Thai speech/OCR/translate toolbox (redsv)

Self-hosted Thai AI tools running on redsv (CPU-first) with GPU helpers on redrevival.
Web UI: `https://redsv.tailb6b666.ts.net/trans/` (ai-nginx → :1246)

## Components

| File | What | Where it runs |
|---|---|---|
| `asr_server.py` | Main service :1246 (pm2 `asr-edge`). 4-tab web app: WRITE (text→Thai translate), TRANSLATE (URL → mirrored Thai page + txt/md/pdf), OCR (batch image queue, stop/skip/reorder), TRANSCRIBE (mic/upload → Thai text, timestamps, optional pyannote speaker labels, history, txt/srt export) | redsv CPU (ONNX) |
| `timed_asr.py` | Timed decode wrapper for OpenThai ASR Edge TDT — emits segments `{start,end,text}` (1 frame = 0.08s) | redsv CPU |
| `url_translate.py` | URL→Thai mirror worker: fetches page, translates text nodes in place via Typhoon (:1240), preserves layout via `<base>`, exports txt/md/pdf. BOOST mode: asks deck to pause Qwythos (:1238) for full-GPU Typhoon, auto-restores after | redsv |
| `udl_diarize.py` | UDL "Separate speakers" backend (see `~/udl/DIARIZE_CONTRACT.md`): pyannote GPU on redrevival:8465 + per-turn OpenThai ASR → `[SPEAKER n] HH:MM:SS.s text` lines + .srt | GPU redrevival, ASR on redsv |
| `edge_onnx_runner.py` | Copy of iapp's `edge_onnx.py` runtime (Frontend, EdgeASR, split_at_pauses) | CPU |

## Models (not in repo — download from HF)

- `iapp/OpenThai2.1-ASR-Edge-20261205` (onnx/*, 260MB) → `model/onnx/`
- `iapp/OpenThai2.2-OCR-Text-20261127` (8MB ONNX) → `ocr-text/`
- Typhoon Translate 1.5 4B Q6_K → served by llama.cpp `typhoon-translate` pm2 on :1240
- pyannote/speaker-diarization-community-1 (gated, needs HF token; runs on redrevival GPU)

## APIs (:1246)

```
POST /transcribe[?diarize=1]   body=audio/video bytes → {text, seconds, wall, rtf, segments[]}
POST /ocr                      body=image bytes       → {text, lines, wall}
POST /translate-text           body=text              → {th}
POST /pages                    {"url", "boost":bool}  → {id}     (background mirror job)
GET  /pages/<id>/html          mirrored Thai page
GET  /pages/<id>/export?fmt=txt|md|pdf
GET  /scripts, /scripts/<id>, POST /scripts, DELETE /scripts/<id>
GET  /export/<id>?fmt=txt|srt
GET  /health
```

## Deploy (redsv)

```bash
pip3 install --user --break-system-packages onnxruntime sentencepiece soundfile numpy \
  huggingface_hub beautifulsoup4 lxml requests fpdf2 edge-tts opencv-python-headless pyclipper
hf download iapp/OpenThai2.1-ASR-Edge-20261205 --include "onnx/*" --local-dir model
hf download iapp/OpenThai2.2-OCR-Text-20261127 --local-dir ocr-text
pm2 start python3 --name asr-edge -- -u /path/to/asr_server.py && pm2 save
# ai-nginx (chattr +i gated): /trans → http://172.18.0.1:1246/ with
#   proxy_http_version 1.0 + proxy_set_header Connection "close"  (python BaseHTTP needs it)
#   docker restart ai-nginx after conf edits (bind-mount inode gotcha)
```

## Measured performance (redsv i5-7400 CPU, no GPU)

| Task | Speed |
|---|---|
| ASR TDT head | 58× RT (8 threads), 93× with CTC head |
| ASR on 16.6-min podcast | 54s (18× RT with pause-splitting) |
| OCR | 0.14s/page, 98% confidence |
| Page translate | CPU Typhoon ~18× RT of decode time; BOOST (GPU Typhoon) ~10-15× faster |
| Diarization (GPU redrevival) | 39× RT; CPU fallback ~0.3-0.5× RT |

## Related

- UDL downloader: `~/udl/udl.py` (:8020) — its "Separate speakers" calls `udl_diarize.py` contract
- Deck: ASR Edge card shows state/model/links + START/STOP
- nginx gotchas: see `redresist/ai-stack` incidents/2026-12-07 (bind-mount inode + python http.server 1.0)
