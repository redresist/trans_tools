#!/usr/bin/env python3
"""Background URL->Thai-mirror worker for asr_server.py (imported there).
Fetches a web page, translates every text node EN->TH with Typhoon (:1240),
keeps layout/assets hotlinked from origin, stores the mirrored HTML, and
produces txt/md/pdf exports. Results land in BASE/pages/<id>.html etc."""
import json, os, re, time, uuid, hashlib, threading
import requests
from bs4 import BeautifulSoup

BASE = os.path.dirname(os.path.abspath(__file__))
PAGES_DIR = os.path.join(BASE, "pages")
FONT = os.path.join(BASE, "fonts", "Sarabun-Regular.ttf")
os.makedirs(PAGES_DIR, exist_ok=True)
TYPHOON = "http://127.0.0.1:1240/v1/chat/completions"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"}

_JOBS_LOCK = threading.Lock()
_JOBS = {}   # id -> {status, pct, title, error, ...}
BOOST_WAIT = {"flag": False}   # set by /pages POST when boost tick is on

_DECK_TOGGLE = ("http://127.0.0.1:8768/api/toggle", {"X-Token": "deck-fleet-2026",
                "Content-Type": "application/json"})

def _deck_boost(action, timeout=120):
    """Ask the deck to boost/restore via svboost toggle. Returns msg."""
    try:
        payload = json.dumps({"kind": "svboost", "id": "boost", "action": action}).encode()
        req = requests.Request("POST", _DECK_TOGGLE[0], data=payload, headers=_DECK_TOGGLE[1]).prepare()
        with requests.Session() as s:
            r = s.send(req, timeout=timeout)
        d = r.json()
        return d.get("msg") or ("ok" if d.get("ok") else str(d))
    except Exception as e:
        return "deck unreachable: %s" % str(e)[:80]

def _boost_on():
    return _deck_boost("on")

def _boost_off():
    return _deck_boost("off")

def _typhoon_boost_running():
    """unused: kept as documentation — boost state lives in deck /api/state (sv.boost.on)."""
    return False

def _boost_is_on():
    """Check via deck /api/state (sv.boost.on) — authoritative."""
    try:
        r = requests.get("http://127.0.0.1:8768/api/state",
                         headers={"X-Token": "deck-fleet-2026"}, timeout=10)
        d = r.json()
        self_ = d.get("self") or {}
        return bool((self_.get("boost") or {}).get("on"))
    except Exception:
        return False

def _save_job(jid, **kw):
    with _JOBS_LOCK:
        j = _JOBS.setdefault(jid, {"id": jid, "status": "queued", "pct": 0, "url": None,
                                   "title": None, "blocks": 0, "done": 0, "error": None, "ts": time.time()})
        j.update(kw); j["ts"] = time.time()
        _prune()
        return j

def _prune():
    # keep the newest 100 jobs in memory
    if len(_JOBS) > 100:
        for jid in sorted(_JOBS, key=lambda k: _JOBS[k]["ts"])[:len(_JOBS) - 100]:
            _JOBS.pop(jid, None)

def jobs_snapshot():
    with _JOBS_LOCK:
        return sorted(_JOBS.values(), key=lambda j: -j["ts"])[:50]

def typhoon_th(text, timeout=600):
    body = json.dumps({"model": "typhoon", "messages": [
        {"role": "system", "content": "Translate to Thai. Output the translation only."},
        {"role": "user", "content": text}], "temperature": 0}).encode()
    req = requests.Request("POST", TYPHOON, data=body, headers={"Content-Type": "application/json"}).prepare()
    with requests.Session() as s:
        r = s.send(req, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()

# --------------- text block extraction ---------------
SKIP_TAGS = {"script", "style", "noscript", "svg", "code", "pre", "textarea", "template"}

def translate_soup(soup, jid=None, cache=None):
    """Translate every text node in place. Returns (blocks_total, done)."""
    cache = cache if cache is not None else {}
    nodes = [n for n in soup.find_all(string=True)
             if (n.parent.name not in SKIP_TAGS)
             and len(n.strip()) >= 2
             and re.search(r"[A-Za-z]", n)]
    total = len(nodes)
    if jid:
        _save_job(jid, blocks=total, status="translating")
    done = 0
    batch, batch_nodes = [], []
    def flush():
        nonlocal done, batch, batch_nodes
        if not batch:
            return
        joined = "\n@@@\n".join(batch)
        try:
            th = typhoon_th(joined)
            parts = th.split("@@@")
        except Exception:
            parts = batch  # network hiccup: keep originals
        # line-count mismatch -> fall back to per-node translate
        if len(parts) != len(batch_nodes):
            parts = []
            for b in batch_nodes:
                try:
                    parts.append(typhoon_th(b))
                except Exception:
                    parts.append(b)
        for node, th in zip(batch_nodes, parts):
            node.replace_with(th.strip())
        done += len(batch_nodes)
        if jid:
            _save_job(jid, done=done, pct=int(done / max(1, total) * 100))
        batch, batch_nodes = [], []
    for n in nodes:
        t = " ".join(n.strip().split())
        if t in cache:
            n.replace_with(cache[t]); done += 1; continue
        batch.append(t); batch_nodes.append(n)
        if len(batch) >= 8:
            flush()
    flush()
    return total, done

# --------------- page fetch + mirror ---------------

def run_page_job(jid, url, boost=False):
    restored = False
    try:
        if boost:
            # don't pause Qwythos if it's busy — fall back to CPU speed instead
            if _boost_is_on():
                _save_job(jid, status="boost already on", boost_active=True)
                restored = True
            else:
                _save_job(jid, status="boost: pausing qwythos…")
                msg = _boost_on()
                _save_job(jid, status="boost: %s" % msg[:80])
                for _ in range(30):
                    time.sleep(1)
                    if _boost_is_on():
                        restored = True
                        _save_job(jid, status="boost ON (full gpu)", boost_active=True)
                        break
                if not restored:
                    _save_job(jid, status="boost failed (qwythos busy?) — cpu mode")
        _save_job(jid, url=url, status="fetching")
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        from bs4 import BeautifulSoup
        ctype = r.headers.get("content-type", "")
        if "html" not in ctype and not r.text.lstrip().lower().startswith("<"):
            # plain text / markdown-ish
            _save_job(jid, status="translating")
            blocks = [b for b in re.split(r"\n\s*\n", r.text) if b.strip() and re.search(r"[A-Za-z]", b)]
            _save_job(jid, blocks=len(blocks))
            th = typhoon_th("\n@@@\n".join(blocks[:400]))
            parts = th.split("@@@")
            if len(parts) != len(blocks[:400]):
                parts = [typhoon_th(b) for b in blocks[:400]]
            mapped = "\n\n".join(parts)
            _save_job(jid, status="done", pct=100, title=url.rsplit("/", 1)[-1] or url)
            _write_exports(jid, title=url, html=None, text_plain=mapped)
            return
        soup = BeautifulSoup(r.text, "lxml")
        title = soup.title.string.strip() if soup.title and soup.title.string else url
        _save_job(jid, title=title)
        translate_soup(soup, jid=jid)
        # strip scripts+styles (they reference origin and pollute get_text)
        for tag in soup.find_all(["script", "style"]):
            tag.decompose()
        base = soup.new_tag("base", href=url)
        if soup.head:
            soup.head.insert(0, base)
        banner = soup.new_tag("div")
        banner.attrs = {"style": "position:fixed;bottom:8px;right:8px;background:#000c;color:#8ab4f8;"
                                  "padding:4px 10px;border-radius:6px;font:12px sans-serif;z-index:99999"}
        banner.string = "TL: " + url
        if soup.body:
            soup.body.append(banner)
        html = str(soup)
        # plain text AFTER stripping, so style/script content never leaks into exports
        body_soup = soup.body if soup.body else soup
        plain = "\n\n".join(x.strip() for x in body_soup.get_text("\n").split("\n") if x.strip() and x.strip().upper() != "HTML")
        _save_job(jid, status="done", pct=100)
        _write_exports(jid, title=title, html=html, text_plain=plain)
    except Exception as e:
        _save_job(jid, status="error", error=str(e)[:300])
    finally:
        if restored:
            _save_job(jid, status="restoring qwythos…")
            _boost_off()
            _save_job(jid, boost_active=False)
            _save_job(jid, status="qwythos restored")

def _write_exports(jid, title, html, text_plain):
    meta_path = os.path.join(PAGES_DIR, jid + ".json")
    rec = {"id": jid, "title": title, "ts": time.time()}
    if os.path.isfile(meta_path):
        rec.update(json.load(open(meta_path)))
    rec["html"] = html
    rec["text"] = text_plain
    with open(meta_path, "w") as f:
        json.dump(rec, f, ensure_ascii=False)

# --------------- exports ---------------

def export_txt(jid):
    rec = _load(jid)
    return (rec.get("text") or rec.get("plain") or rec.get("text_th") or "").encode()

def export_md(jid):
    rec = _load(jid)
    body = rec.get("text") or ""
    return f"# {rec.get('title', jid)}\n\n{body}\n".encode()

def export_pdf(jid):
    from fpdf import FPDF
    rec = _load(jid)
    pdf = FPDF()
    pdf.add_page()
    pdf.add_font("sarabun", "", FONT)
    pdf.set_font("sarabun", size=12)
    pdf.set_auto_page_break(auto=True, margin=15)
    title = rec.get("title") or jid
    try:
        pdf.add_font("sarabun-b", "", FONT)  # same face, fpdf needs distinct name for bold flag
    except Exception:
        pass
    pdf.multi_cell(0, 8, title, align="L")
    pdf.ln(2)
    body = rec.get("text") or rec.get("plain") or ""
    for para in body.split("\n\n"):
        para = para.strip()
        if para:
            pdf.multi_cell(0, 7, para)
            pdf.ln(1)
    return bytes(pdf.output())

def _load(jid):
    p = os.path.join(PAGES_DIR, jid + ".json")
    if not os.path.isfile(p):
        return {}
    return json.load(open(p))

def list_pages():
    out = []
    for fn in os.listdir(PAGES_DIR):
        if not fn.endswith(".json"):
            continue
        try:
            r = json.load(open(os.path.join(PAGES_DIR, fn)))
            out.append({"id": r.get("id"), "title": r.get("title"), "url": r.get("url"),
                        "ts": r.get("ts", 0), "status": "done"})
        except Exception:
            continue
    out.sort(key=lambda r: -r.get("ts", 0))
    return out[:100]

def get_page(jid):
    rec = _load(jid)
    return rec.get("html")

def submit_page(url, boost=False):
    jid = uuid.uuid4().hex[:12]
    _save_job(jid, url=url, boost=bool(boost), status="queued")
    threading.Thread(target=run_page_job, args=(jid, url, bool(boost)), daemon=True).start()
    return jid
