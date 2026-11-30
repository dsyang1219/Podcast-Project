#!/usr/bin/env python3
"""Local server for the human pairwise check.
    .venv/bin/python step4_ideology/human_pairs/serve.py [port]   (default 8766)
then open http://localhost:8766/ . Serves index.html from this folder and
pairs.json from data/output/pairwise/human/; judgments are appended to
data/output/pairwise/human/judgments_<coder>.csv (one row per answer; the last
answer per pair counts). Nothing leaves the machine."""
import csv, json, os, re, sys, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/output/pairwise/human"
FIELDS = ["pair_id", "coder", "answer", "note", "seconds", "timestamp", "view"]


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def log_message(self, *a): pass

    def _send(self, body: bytes, ctype="application/json", code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/pairs.json":
            return self._send((DATA / "pairs.json").read_bytes())
        m = re.fullmatch(r"/judgments/([a-z0-9_\-]{1,32})", self.path)
        if m:
            p = DATA / f"judgments_{m.group(1)}.csv"; out = {}
            if p.exists():
                for row in csv.DictReader(open(p, newline="", encoding="utf-8")):
                    out[row["pair_id"]] = {"answer": row["answer"], "note": row["note"]}
            return self._send(json.dumps(out).encode())
        if self.path == "/status":
            out = {p.stem[len("judgments_"):]: len({r["pair_id"] for r in csv.DictReader(open(p, newline="", encoding="utf-8"))}) for p in DATA.glob("judgments_*.csv")}
            return self._send(json.dumps(out).encode())
        if self.path in ("/", ""):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        if self.path != "/judge":
            return self._send(b"not found", "text/plain", 404)
        n = int(self.headers.get("Content-Length", "0"))
        d = json.loads(self.rfile.read(n).decode("utf-8"))
        coder = re.sub(r"[^a-z0-9_\-]", "", str(d.get("coder", "")).lower())[:32]
        if not coder or d.get("answer") not in ("A", "B", "Tie") or not re.fullmatch(r"h\d{3}", str(d.get("pair_id", ""))):
            return self._send(b"bad request", "text/plain", 400)
        p = DATA / f"judgments_{coder}.csv"; new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new: w.writeheader()
            w.writerow({"pair_id": d["pair_id"], "coder": coder, "answer": d["answer"], "note": str(d.get("note", ""))[:500].replace("\n", " "),
                        "seconds": round(float(d.get("seconds", 0)), 1), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "view": str(d.get("view", ""))[:20]})
        return self._send(b'{"ok":true}')


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    print(f"serving on http://localhost:{port}/  (judgments -> {DATA})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
