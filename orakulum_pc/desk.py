"""Čo počítač robí: pamätá si telefóny, prácu aj hotové siete a odpovedá na otázky telefónu."""
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import astuple
from pathlib import Path

from . import VERSION, learn, link, pack, skuska
from .net import FIVE, Drum, read

HISTORY = 10


def home():
    base = os.environ.get("ORAKULUM_DATA") or (os.path.join(os.environ["LOCALAPPDATA"], "Orakulum") if os.name == "nt" and "LOCALAPPDATA" in os.environ else os.path.expanduser("~/.orakulum"))
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(base)


def put(path, data):
    """Zápis cez dočasný súbor, aby výpadok prúdu nenechal polovicu."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode())
    os.replace(tmp, path)


guard = None


def awake(on):
    """Kým sa učí, systém nesmie počítač uspať."""
    global guard
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (1 if on else 0))
    elif sys.platform.startswith("linux"):
        if guard:
            guard.stdin.close()
            guard.wait()
            guard = None
        if on and shutil.which("systemd-inhibit"):
            # cat skončí spolu s programom aj pri páde, takže zákaz spánku po ňom neostane.
            guard = subprocess.Popen(["systemd-inhibit", "--what=idle:sleep", "--who=Orákulum", "--why=Učí sa sieť", "cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def check(job):
    """Práca prišla zo siete, preto sa z nej berie len to, čo dáva zmysel."""
    draws = job["tahy"]
    parts = job["casti"]
    if not re.fullmatch(r"[0-9a-f]{8,64}", str(job["id"])):
        raise ValueError("Chybné označenie práce.")
    # Appka do verzie 3.0 osudie neposielala, učila sa tu len LOTO 5 z 35.
    drum = Drum(*job["osudie"]) if job.get("osudie") else FIVE
    if not isinstance(draws, list) or not 60 <= len(draws) <= 20_000 or any(type(m) is not int or m < 0 or m >> drum.pool or m.bit_count() != drum.pick for m in draws):
        raise ValueError("Chybné ťahy.")
    if len(parts) != 4 or any(type(p) is not int for p in parts) or not drum.warmup <= parts[0] <= parts[1] - 30 or not parts[1] <= parts[2] <= parts[3] - 5 or parts[3] > len(draws):
        raise ValueError("Chybné rozdelenie ťahov.")
    seen = job.get("od")
    if seen is not None and (len(seen) != len(draws) or any(type(s) is not int or not 0 <= s <= t or seen[s] != s for t, s in enumerate(seen))):
        raise ValueError("Žrebovania nejdú za sebou.")
    size = job["velkost"]
    if size not in learn.SIZES:
        raise ValueError("Neznáma veľkosť siete.")
    return {"id": job["id"], "hra": str(job.get("hra", "LOTO 5 z 35"))[:40], "cast": str(job.get("cast", ""))[:40], "kluc": str(job.get("kluc", ""))[:40], "osudie": list(astuple(drum)), "od": seen, "tahy": draws, "casti": parts, "velkost": size, "sekundy": max(30, min(8 * 3600, int(job["sekundy"]))),
            "seed": int(job["seed"]) & 0x7FFFFFFF}


class Desk:
    def __init__(self, root=None):
        self.root = Path(root) if root else home()
        (self.root / "prace").mkdir(parents=True, exist_ok=True)
        (self.root / "modely").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.pairing = link.Pairing()
        self.name = socket.gethostname()
        f = self.root / "stav.json"
        self.state = json.loads(f.read_text("utf-8")) if f.exists() else {"id": secrets.token_hex(8), "telefony": {}, "zariadenie": "auto"}
        self.id = self.state["id"]
        self.devices, self.warning = learn.devices(), ""
        self.trust()
        self.last = {}
        self.jobs = {}
        for d in (self.root / "prace").iterdir():
            try:
                self.jobs[d.name] = json.loads((d / "priebeh.json").read_text("utf-8"))
            except (OSError, ValueError):
                continue
        self.wake = threading.Event()
        self.current = None
        self.finish = False
        self.closing = False
        threading.Thread(target=self.work, daemon=True, name="ucenie").start()

    # ---- telefóny ----

    def store(self):
        put(self.root / "stav.json", self.state)

    def pair(self, name):
        with self.lock:
            pid, secret = secrets.token_hex(8), secrets.token_hex(32)
            self.state["telefony"][pid] = {"meno": name, "tajne": secret, "od": int(time.time())}
            self.store()
        return {"typ": "sparovane", "kto": pid, "tajne": secret, "id": self.id, "pc": self.name, "zariadenie": self.label()}

    def phone(self, pid):
        with self.lock:
            p = self.state["telefony"].get(pid)
            return {"id": pid, **p} if p else None

    def forget(self, pid):
        with self.lock:
            self.state["telefony"].pop(pid, None)
            self.store()

    def seen(self, phone):
        self.last[phone["id"]] = time.time()

    # ---- zariadenie ----

    def trust(self):
        """Kartu AMD alebo Intel pred prvým použitím vyskúša. Zlý ovládač vie program aj zhodiť, vtedy sa učí na procesore."""
        device, name = self.devices[0]
        if device == "cpu":
            if os.environ.get("ORAKULUM_KARTA", "cpu") != "cpu":
                self.warning = "Grafickú kartu PyTorch nevidí, učí sa na procesore. Zvyčajne pomôže aktuálny ovládač, na Linuxe aj práva na kartu (pozri README)."
            return
        if not skuska.needed(device):
            return
        key = f"{VERSION} {skuska.build()} {name}"
        if self.state.get("overene") == key:
            return
        print(f"  Skúšam kartu {name}, prvý raz to môže trvať pár minút.", flush=True)
        why = skuska.check(device)
        if why:
            print(f"  {why}", flush=True)
            self.devices = self.devices[1:]
            self.warning = f"Karta {name} neprešla skúškou, učí sa na procesore. Skús novší ovládač."
        else:
            self.state["overene"] = key
            self.store()

    def device(self):
        names = [d for d, _ in self.devices]
        want = self.state.get("zariadenie", "auto")
        return want if want in names else names[0]

    def label(self):
        return dict(self.devices)[self.device()]

    def use(self, device):
        self.state["zariadenie"] = device
        self.store()

    # ---- práca ----

    def path(self, job):
        return self.root / "prace" / job

    def note(self, job, **what):
        with self.lock:
            j = self.jobs[job]
            j.update(what)
            put(self.path(job) / "priebeh.json", j)

    def latest(self, pid):
        mine = [j for j in list(self.jobs.values()) if j["telefon"] == pid]
        return max(mine, key=lambda j: j["od"], default=None)

    def answer(self, phone, head, body):
        pid, what = phone["id"], head.get("typ")
        if what == "praca":
            job = check(head)
            with self.lock:
                if job["id"] in self.jobs:
                    if self.jobs[job["id"]]["telefon"] != pid:
                        raise ValueError("Táto práca patrí inému telefónu.")
                    return self.status(pid)
                nets = read(body)
                if astuple(nets[0].drum)[:2] != tuple(job["osudie"][:2]):
                    raise ValueError("Šampión patrí inej hre.")
                for j in self.jobs.values():
                    # Nová požiadavka toho istého telefónu nahradí starú, ktorá ešte nezačala alebo beží.
                    if j["telefon"] == pid and j["stav"] in ("caka", "bezi"):
                        self.cancel(j["id"])
                d = self.path(job["id"])
                d.mkdir(parents=True)
                put(d / "zadanie.json", job)
                put(d / "zaciatok.ork5", body)
                # Sieť tej istej časti hry z knižnice sa pribalí k práci, aby pokračovanie po výpadku začínalo z toho istého.
                shelf = self.root / "modely" / ((job.get("kluc") or "loto5z35:0").replace(":", "-") + ".ork5")
                if re.fullmatch(r"[a-z0-9]{1,32}-[01]\.ork5", shelf.name) and shelf.exists():
                    put(d / "kniznica.ork5", shelf.read_bytes())
                self.jobs[job["id"]] = {"id": job["id"], "telefon": pid, "stav": "caka", "od": time.time(), "sekundy": job["sekundy"], "velkost": job["velkost"], "hra": job["hra"], "cast": job["cast"], "kluc": job["kluc"], "nahoda": Drum(*job["osudie"]).chance, "ubehlo": 0, "vyskusane": 0}
                self.note(job["id"])
            self.wake.set()
            return self.status(pid)
        if what == "stav":
            return self.status(pid)
        j = self.jobs.get(str(head.get("id")))
        if j is None or j["telefon"] != pid:
            raise ValueError("Túto prácu počítač nepozná.")
        if what == "koniec":
            self.end(j["id"])
            return self.status(pid)
        if what == "zrus":
            self.cancel(j["id"])
            return self.status(pid)
        if what == "model":
            raw = (self.path(j["id"]) / "model.ork5").read_bytes() if j["stav"] == "hotovo" else None
            if raw is None:
                raise ValueError("Sieť ešte nie je hotová.")
            return {"typ": "model", "id": j["id"], "sha": hashlib.sha256(raw).hexdigest(), "kluc": j.get("kluc", ""), "popis": j.get("popis", ""), "vyskusane": j["vyskusane"], "poslanie": j.get("poslanie", 1), "zariadenie": j.get("zariadenie", "")}, raw
        if what == "prijate":
            # Potvrdí sa len to poslanie, ktoré telefón naozaj dostal, aby sa medzitým vyžiadané nové nestratilo.
            if int(head.get("poslanie", 0)) == j.get("poslanie", 1):
                self.note(j["id"], dorucene=True, dorucene_o=time.time())
            return self.status(pid)
        raise ValueError("Neznáma požiadavka.")

    def status(self, pid):
        j = self.latest(pid)
        out = {"typ": "stav", "verzia": VERSION, "pc": self.name, "zariadenie": self.label()}
        if j:
            keys = ("id", "stav", "sekundy", "ubehlo", "vyskusane", "uloha", "siet", "parametre", "najlepsia", "sprava", "velkost", "poslanie", "dorucene", "popis", "hra", "cast")
            out["praca"] = {k: j[k] for k in keys if k in j} | {"krivka": j.get("krivka", [])[-60:]}
        return out, b""

    def end(self, job):
        """Skončí skôr a pošle to najlepšie, čo dovtedy našiel."""
        if self.current == job:
            self.finish = True

    def cancel(self, job):
        with self.lock:
            if self.jobs[job]["stav"] in ("caka", "bezi"):
                self.note(job, stav="zrusene", krivka=[])

    def resend(self, job):
        """Pošle hotovú sieť znova: telefón si ju vyzdvihne, len čo sa ozve."""
        with self.lock:
            j = self.jobs[job]
            if j["stav"] == "hotovo":
                self.note(job, dorucene=False, poslanie=j.get("poslanie", 1) + 1, od=time.time() if j is not self.latest(j["telefon"]) else j["od"])

    def work(self):
        while not self.closing:
            todo = sorted((j for j in list(self.jobs.values()) if j["stav"] in ("caka", "bezi")), key=lambda j: j["od"])
            if not todo:
                self.wake.wait(2)
                self.wake.clear()
                continue
            job = todo[0]["id"]
            try:
                awake(True)
                self.do(job)
            except Exception as e:
                traceback.print_exc()
                with self.lock:
                    if self.jobs[job]["stav"] != "zrusene":
                        self.note(job, stav="chyba", sprava=f"Učenie zlyhalo: {e}"[:300])
            finally:
                awake(False)
                self.current = None
            self.tidy()

    def do(self, job):
        d, j = self.path(job), self.jobs[job]
        self.current, self.finish = job, False
        device = self.device()
        task = json.loads((d / "zadanie.json").read_text("utf-8"))
        kept = set()  # po výpadku uprostred zápisu tu môže byť tá istá sieť dvakrát
        for f in [*d.glob("najlepsia-*.ork5"), *d.glob("nova-*.ork5")]:
            kept.add((float(f.stem.split("-", 2)[2]), f.read_bytes()))
        kept = sorted(kept, key=lambda k: k[0])
        base, begun = j["ubehlo"], time.monotonic()
        shown = [0.0]
        with self.lock:
            # Telefón mohol prácu zahodiť práve vo chvíli, keď prišla na rad.
            if j["stav"] == "zrusene":
                return
            self.note(job, stav="bezi", zariadenie=dict(self.devices)[device], sprava="")

        def spent():
            return base + time.monotonic() - begun

        def go():
            return not (self.finish or self.closing or self.jobs[job]["stav"] == "zrusene" or spent() >= j["sekundy"])

        def on(**what):
            with self.lock:
                self.jobs[job].update(what, ubehlo=spent())
                if time.monotonic() - shown[0] > 10:
                    shown[0] = time.monotonic()
                    self.note(job)

        def save(best, tried):
            for i, (loss, raw) in enumerate(best):
                put(d / f"nova-{i}-{loss!r}.ork5", raw)
            for f in d.glob("najlepsia-*"):
                f.unlink()
            for f in d.glob("nova-*.ork5"):
                f.rename(d / f.name.replace("nova", "najlepsia", 1))
            self.note(job, vyskusane=tried, ubehlo=spent())

        more = d / "kniznica.ork5"
        s = learn.Search(task, (d / "zaciatok.ork5").read_bytes(), device, kept, j["vyskusane"], save, on, go, more.read_bytes() if more.exists() else None)
        found = s.run(lambda: j["sekundy"] - spent())
        if found is not None:
            loss, raw = found
            nets = read(raw)
            put(d / "model.ork5", raw)
            what = nets[0].config.describe() if len(nets) == 1 else f"Súbor {len(nets)} sietí"
        with self.lock:
            if self.closing or j["stav"] == "zrusene":
                return
            if found is None:
                self.note(job, stav="chyba", ubehlo=spent(), sprava="Za ten čas sa nestihla dotrénovať ani jedna sieť.")
                return
            self.note(job, stav="hotovo", najlepsia=loss, popis=what, velkost_b=len(raw), poslanie=1, dorucene=False, ubehlo=min(spent(), j["sekundy"]), koniec=time.time())
            self.shelve(j, task, raw, loss, what)

    # ---- knižnica sietí: samostatný import a export ----
    # Posledná hotová alebo importovaná sieť každej časti hry. S telefónmi, prácami ani nastavením nemá nič spoločné:
    # žije v priečinku modely a opisuje ju kniznica.json.

    def shelf(self):
        f = self.root / "modely" / "kniznica.json"
        try:
            return json.loads(f.read_text("utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            return {}

    def shelve(self, j, task, raw, loss, what):
        """Hotová sieť práce ide do knižnice pod svojou hrou a časťou. Stará appka kľúč neposielala, učila len LOTO 5 z 35."""
        game, _, part = (j.get("kluc") or "loto5z35:0").partition(":")
        if game not in pack.GAMES or part not in ("0", "1") or int(part) >= len(pack.GAMES[game][1]):
            return
        if tuple(pack.describe(raw)["osudie"]) != pack.GAMES[game][1][int(part)]:
            return  # osudie hry sa medzitým zmenilo
        with self.lock:
            books = self.shelf()
            put(self.root / "modely" / f"{game}-{part}.ork5", raw)
            books[f"{game}-{part}"] = {"hra": game, "cast": int(part), "povod": "natrénovaná tu", "trenovane": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "trenovanePo": "", "epochy": 0,
                                       "popis": what, "validacia": loss, "sha256": pack.sha(raw), "seed": task.get("seed")}
            put(self.root / "modely" / "kniznica.json", books)

    def models(self):
        """Prehľad pre okno programu: každá časť každej hry, aj tá bez siete."""
        books, out = self.shelf(), []
        for game, (_, drums) in pack.GAMES.items():
            for part, (pool, _) in enumerate(drums):
                b = books.get(f"{game}-{part}")
                ok = b is not None and (self.root / "modely" / f"{game}-{part}.ork5").exists()
                out.append({"kluc": f"{game}-{part}", "nazov": pack.label(game, part), "nahoda": math.log(pool), **({k: b.get(k) for k in ("povod", "trenovane", "trenovanePo", "popis", "validacia", "epochy")} if ok else {})})
        return out

    def export_models(self):
        books, models = self.shelf(), []
        for key, b in books.items():
            f = self.root / "modely" / f"{key}.ork5"
            if f.exists():
                models.append({**b, "raw": f.read_bytes()})
        return pack.write_pack(models, f"Orákulum pre počítač {VERSION}, {self.name}", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def import_models(self, raw):
        """Balík sa najprv celý overí v pamäti. Potom sa pôvodné siete odložia do zálohy, nové sa zapíšu a znova prečítajú z disku;
        keď niečo nesedí, záloha sa vráti. Vráti mená prijatých sietí."""
        _, _, models = pack.read_pack(raw)
        d, backup = self.root / "modely", self.root / "modely-zaloha"
        with self.lock:
            shutil.rmtree(backup, ignore_errors=True)
            shutil.copytree(d, backup)
            try:
                books = self.shelf()
                for m in models:
                    key = f"{m['hra']}-{m['cast']}"
                    put(d / f"{key}.ork5", m["raw"])
                    books[key] = {k: m[k] for k in ("hra", "cast", "trenovane", "trenovanePo", "epochy", "popis", "validacia", "trening", "sha256", "seed")} | {"povod": "importovaná zo súboru"}
                put(d / "kniznica.json", books)
                for m in models:
                    # To, čo je na disku, sa musí dať načítať a sedieť s balíkom.
                    back = (d / f"{m['hra']}-{m['cast']}.ork5").read_bytes()
                    if pack.sha(back) != m["sha256"]:
                        raise pack.PackError("Uložená sieť nesedí s balíkom.")
                    self.probe(back)
            except Exception as e:
                shutil.rmtree(d, ignore_errors=True)
                shutil.copytree(backup, d)
                shutil.rmtree(backup, ignore_errors=True)
                raise pack.PackError(f"Import sa nepodaril, pôvodné siete ostali bez zmeny. {e}") from None
            shutil.rmtree(backup, ignore_errors=True)
        return [pack.label(m["hra"], m["cast"]) for m in models]

    def probe(self, raw):
        """Sieť musí dať na skúšobných ťahoch konečné skóre."""
        import torch
        from .net import Data
        for n in read(raw):
            k, pick = n.drum.pool, n.drum.pick
            masks = [sum(1 << ((t * 7 + i * 3) % k) for i in range(pick)) for t in range(80)]
            masks = [m if m.bit_count() == pick else (1 << pick) - 1 for m in masks]
            with torch.inference_mode():
                if not torch.isfinite(n.eval()(Data(masks, drum=n.drum), torch.tensor([80]))).all():
                    raise pack.PackError("Sieť dáva nezmyselné skóre.")

    def drop_model(self, key):
        """Odstráni sieť z knižnice; časť hry je potom v pôvodnom stave, bez siete."""
        with self.lock:
            books = self.shelf()
            if books.pop(key, None) is not None:
                put(self.root / "modely" / "kniznica.json", books)
            if re.fullmatch(r"[a-z0-9]{1,32}-[01]", key):
                (self.root / "modely" / f"{key}.ork5").unlink(missing_ok=True)

    def tidy(self):
        """Necháva posledných desať prác, aby sa dali poslať znova."""
        with self.lock:
            old = sorted((j for j in self.jobs.values() if j["stav"] not in ("caka", "bezi")), key=lambda j: -j["od"])[HISTORY:]
            for j in old:
                shutil.rmtree(self.path(j["id"]), ignore_errors=True)
                self.jobs.pop(j["id"], None)

    def close(self):
        self.closing = True
        self.wake.set()
