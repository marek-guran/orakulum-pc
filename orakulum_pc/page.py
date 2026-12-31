"""Okno programu: stránka, ktorú vidí len tento počítač."""
import json
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlsplit

from . import VERSION, link
from .pack import MAX_TOTAL, PackError

# Obrázky guľôčok si stránka počíta sama a vkladá ako data:, nič iné zvonka nenačíta.
CSP = "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'"
TYPES = {"html": "text/html; charset=utf-8", "ttf": "font/ttf"}


class Page(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, desk, port):
        self.desk, self.token = desk, secrets.token_urlsafe(24)
        super().__init__(("127.0.0.1", port), Handler)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/?t={self.token}"


def view(desk):
    with desk.lock:
        phones = [{"id": i, "meno": p["meno"], "videny": desk.last.get(i)} for i, p in desk.state["telefony"].items()]
        jobs = sorted(desk.jobs.values(), key=lambda j: -j["od"])
        code = desk.pairing.current()
        return {"verzia": VERSION, "pc": desk.name, "adresy": link.addresses(), "kod": code, "platnost": max(0, int(desk.pairing.until - time.monotonic())), "telefony": phones,
                "zariadenia": [{"id": d, "meno": n} for d, n in desk.devices], "zvolene": desk.state.get("zariadenie", "auto"), "teraz": time.time(), "varovanie": desk.warning,
                "prace": [{k: v for k, v in j.items()} for j in jobs], "modely": desk.models()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def allowed(self):
        # Cudzia stránka v prehliadači nesmie program ovládať: musí sedieť adresa aj náhodný kľúč.
        host = self.headers.get("Host", "")
        return host == f"127.0.0.1:{self.server.server_address[1]}"

    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlsplit(self.path)
        if not self.allowed():
            return self.reply(403, b"")
        if u.path.startswith("/web/") and u.path[5:] in ("anybody.ttf", "instrument.ttf", "instrument600.ttf"):
            return self.reply(200, files(__package__).joinpath("web", u.path[5:]).read_bytes(), TYPES[u.path.rsplit(".", 1)[1]])
        if u.path == "/" and parse_qs(u.query).get("t") == [self.server.token]:
            return self.reply(200, files(__package__).joinpath("web", "index.html").read_bytes(), TYPES["html"])
        if u.path == "/stav" and self.headers.get("X-Kluc") == self.server.token:
            return self.reply(200, json.dumps(view(self.server.desk), ensure_ascii=False).encode())
        if u.path == "/modely/export" and self.headers.get("X-Kluc") == self.server.token:
            try:
                return self.reply(200, self.server.desk.export_models(), "application/zip")
            except PackError as e:
                return self.reply(409, str(e).encode(), "text/plain; charset=utf-8")
        self.reply(404, "Otvor okno cez program Orákulum.".encode(), "text/plain; charset=utf-8")

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Kluc") != self.server.token:
            return self.reply(403, b"")
        size = int(self.headers.get("Content-Length", 0))
        if urlsplit(self.path).path == "/modely/import":
            # Jediná požiadavka s veľkým telom: balík sietí vybraný v okne programu.
            if not 0 < size <= MAX_TOTAL:
                return self.reply(413, "Balík je príliš veľký.".encode(), "text/plain; charset=utf-8")
            try:
                names = self.server.desk.import_models(self.rfile.read(size))
            except PackError as e:
                return self.reply(422, str(e).encode(), "text/plain; charset=utf-8")
            return self.reply(200, json.dumps({"prijate": names}, ensure_ascii=False).encode())
        if size > 4096:
            return self.reply(413, b"")
        desk, q = self.server.desk, json.loads(self.rfile.read(size) or b"{}")
        what, which = q.get("co"), q.get("id")
        if what in ("znova", "koniec", "zrus") and which in desk.jobs:
            {"znova": desk.resend, "koniec": desk.end, "zrus": desk.cancel}[what](which)
        elif what == "odstran":
            desk.drop_model(str(which))
        elif what == "zabudni":
            desk.forget(which)
        elif what == "kod":
            desk.pairing.used()
        elif what == "zariadenie" and which in ("auto", *(d for d, _ in desk.devices)):
            desk.use(which)
        self.reply(200, json.dumps(view(desk), ensure_ascii=False).encode())
