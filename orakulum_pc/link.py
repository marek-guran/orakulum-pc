"""Šifrované spojenie s telefónom po domácej sieti.

Rámec je dĺžka (4 bajty) a obsah. Prvá výmena je otvorená a nesie len náhodné čísla, všetko ďalšie je AES-256-GCM.
Pri párovaní vznikne kľúč z kódu na obrazovke (PBKDF2), potom si počítač a telefón pamätajú náhodné tajomstvo.
Kód sa sieťou nikdy neposiela.
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import socket
import socketserver
import struct
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PORT = 35535
ASK = b"ORAKULUM?1"
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROUNDS = 300_000
CODE_LIFE = 600
MAX_OPEN, MAX_BODY = 4096, 96 * 1024 * 1024


class LinkError(Exception):
    pass


def new_code():
    return "".join(secrets.choice(LETTERS) for _ in range(8))


def code_key(code, salt):
    return hashlib.pbkdf2_hmac("sha256", code.encode(), salt, ROUNDS, 32)


def b64(b):
    return base64.b64encode(b).decode()


class Channel:
    """Jeden smer má jeden kľúč a počítadlo ako jednorazové číslo, takže správu nemožno zopakovať ani vymeniť."""

    def __init__(self, sock, root, a, b, server):
        def key(who):
            return AESGCM(hmac.new(root, b"orakulum|" + who + b"|" + a + b, hashlib.sha256).digest())

        self.sock = sock
        self.tx, self.rx = (key(b"pc"), key(b"mobil")) if server else (key(b"mobil"), key(b"pc"))
        self.sent = self.got = 0

    def send(self, head, body=b""):
        text = json.dumps(head, ensure_ascii=False).encode()
        send_frame(self.sock, self.tx.encrypt(struct.pack(">IQ", 0, self.sent), struct.pack(">I", len(text)) + text + body, None))
        self.sent += 1

    def recv(self, limit=MAX_BODY):
        raw = recv_frame(self.sock, limit)
        try:
            plain = self.rx.decrypt(struct.pack(">IQ", 0, self.got), raw, None)
        except InvalidTag:
            raise LinkError("Kľúč nesedí.") from None
        self.got += 1
        size = struct.unpack(">I", plain[:4])[0]
        head = json.loads(plain[4:4 + size])
        if not isinstance(head, dict):
            raise LinkError("Nezrozumiteľná správa.")
        return head, plain[4 + size:]


def send_frame(sock, data):
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_exact(sock, n):
    parts = bytearray()
    while len(parts) < n:
        p = sock.recv(min(1 << 16, n - len(parts)))
        if not p:
            raise ConnectionError("Spojenie sa prerušilo.")
        parts += p
    return bytes(parts)


def recv_frame(sock, limit):
    n = struct.unpack(">I", recv_exact(sock, 4))[0]
    if n > limit:
        raise LinkError("Priveľká správa.")
    return recv_exact(sock, n)


class Pairing:
    """Platný je vždy len jeden kód, najviac desať minút a päť pokusov."""

    def __init__(self):
        self.lock = threading.Lock()
        self.renew()

    def renew(self):
        self.code, self.until, self.tries = new_code(), time.monotonic() + CODE_LIFE, 0

    def current(self):
        with self.lock:
            if time.monotonic() > self.until or self.tries >= 5:
                self.renew()
            return self.code

    def attempt(self):
        code = self.current()
        with self.lock:
            self.tries += 1
        return code

    def used(self):
        with self.lock:
            self.renew()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        desk, sock = self.server.desk, self.request
        sock.settimeout(20)
        try:
            hello = json.loads(recv_frame(sock, MAX_OPEN))
            a, b = base64.b64decode(hello["a"]), os.urandom(16)
            if hello.get("v") != 1 or len(a) != 16:
                raise LinkError("Iná verzia appky.")
            if hello.get("par"):
                salt = os.urandom(16)
                code = desk.pairing.attempt()
                send_frame(sock, json.dumps({"v": 1, "b": b64(b), "sol": b64(salt)}).encode())
                ch = Channel(sock, code_key(code, salt), a, b, True)
                sock.settimeout(180)  # Pomalému telefónu trvá odvodenie kľúča z kódu dlho.
                head, _ = ch.recv(MAX_OPEN)
                ch.send(desk.pair(str(head.get("meno", "Telefón"))[:60]))
                desk.pairing.used()
                return
            phone = desk.phone(str(hello.get("kto", "")))
            if phone is None:
                send_frame(sock, json.dumps({"v": 1, "chyba": "nesparovany"}).encode())
                return
            send_frame(sock, json.dumps({"v": 1, "b": b64(b)}).encode())
            ch = Channel(sock, bytes.fromhex(phone["tajne"]), a, b, True)
            while True:
                head, body = ch.recv()
                try:
                    out, data = desk.answer(phone, head, body)
                except (ValueError, KeyError, TypeError) as e:
                    out, data = {"typ": "chyba", "sprava": str(e) or "Nezrozumiteľná požiadavka."}, b""
                ch.send(out, data)
                desk.seen(phone)
                # Telefón sa pri sledovaní pýta každé dve sekundy, dlhšie ticho je prerušené spojenie.
                sock.settimeout(60)
        except (OSError, ValueError, KeyError, TypeError, LinkError):
            pass  # Telefón sa pripojí znova, práca beží ďalej.


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def __init__(self, desk, port=PORT):
        self.desk = desk
        super().__init__(("0.0.0.0", port), Handler)


def beacon(desk, port, stop):
    """Odpovie telefónu, ktorý hľadá počítač v sieti."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    s.settimeout(1)
    while not stop.is_set():
        try:
            data, who = s.recvfrom(64)
            if data == ASK:
                s.sendto(json.dumps({"id": desk.id, "pc": desk.name, "port": port}, ensure_ascii=False).encode(), who)
        except OSError:
            continue
    s.close()


def addresses():
    """Adresy počítača v domácej sieti, keď ho telefón nenájde sám."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.0.1", 9))  # Nič sa neposiela, len sa zistí, cez ktorú kartu by to išlo.
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        found += [a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    return [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254."))]
