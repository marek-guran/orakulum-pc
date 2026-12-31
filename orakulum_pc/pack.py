"""Samostatný prenos natrénovaných sietí: ZIP s manifest.json a súbormi modely/<hra>-<časť>.ork5.
Ten istý formát píše a číta appka (core/nn/ModelPack.kt) a trénovanie v :trainer. Kto zmení jednu stranu, zmení aj druhú."""
import hashlib
import io
import json
import math
import re
import zipfile
import zlib
from dataclasses import astuple

from .net import read

FORMAT, VERSION, MANIFEST = "orakulum-modely", 1, "manifest.json"
NAME = re.compile(r"modely/([a-z0-9]{1,32})-([01])\.ork5")
MAX_FILE, MAX_MANIFEST, MAX_TOTAL, MAX_ENTRIES = 40 << 20, 1 << 20, 400 << 20, 64
# Hra: meno a osudia jej častí (čísel, žrebovaných). Rovnaké ako Games v core/data/Game.kt.
GAMES = {
    "loto5z35": ("LOTO 5 z 35", [(35, 5)]),
    "loto": ("LOTO", [(49, 6)]),
    "extravyplata": ("Extra výplata", [(27, 6), (7, 1)]),
    "vsetkoalebonic": ("Všetko alebo nič", [(22, 11)]),
    "euromiliony": ("Euromilióny", [(33, 7), (6, 1)]),
    "eurojackpot": ("Eurojackpot", [(50, 5), (12, 2)]),
}
PARTS = {"extravyplata": "powerball", "euromiliony": "powerball", "eurojackpot": "euročísla"}


class PackError(ValueError):
    """Balík sa nedá prijať; text je veta pre človeka."""


def label(game, part):
    name = GAMES[game][0]
    return name if len(GAMES[game][1]) == 1 else f"{name}, {PARTS[game] if part else 'hlavné čísla'}"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def describe(raw):
    """Architektúra zo súboru siete."""
    nets = read(raw)
    return {"format": "ORK5", "osudie": list(astuple(nets[0].drum)[:2]), "siete": [n.config.encode() for n in nets], "parametre": sum(n.size for n in nets)}


def same(a, b):
    """Nastavenia siete sú rovnaké, aj keď ich čísla zapísal telefón a počítač inak (5.0E-4 a 0.0005)."""
    def one(x, y):
        if x == y:
            return True
        try:
            u, v = float(x), float(y)
        except ValueError:
            return False
        return abs(u - v) <= 1e-6 * max(abs(u), abs(v))

    x, y = str(a).split(";"), str(b).split(";")
    return len(x) == len(y) and all(one(p, q) for p, q in zip(x, y))


def write_pack(models, source, created):
    """[models] sú slovníky s kľúčmi hra, cast, raw a voliteľne trenovane, trenovanePo, epochy, seed, popis, trening, validacia."""
    out, listed = io.BytesIO(), []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for m in models:
            game, part, raw = m["hra"], int(m["cast"]), m["raw"]
            a = describe(raw)
            if tuple(a["osudie"]) != GAMES[game][1][part]:
                raise PackError(f"Sieť nepatrí hre {GAMES[game][0]}.")
            loss = {"nahoda": math.log(a["osudie"][0])} | {k: m[k] for k in ("trening", "validacia") if isinstance(m.get(k), (int, float)) and math.isfinite(m[k])}
            entry = {"hra": game, "nazov": GAMES[game][0], "cast": part, "subor": f"modely/{game}-{part}.ork5", "sha256": sha(raw), "velkost": len(raw), "architektura": a,
                     "trenovane": m.get("trenovane", ""), "trenovanePo": m.get("trenovanePo", ""), "epochy": int(m.get("epochy", 0)), "popis": m.get("popis", ""), "strata": loss}
            if m.get("seed") is not None:
                entry["seed"] = int(m["seed"])
            listed.append(entry)
            z.writestr(entry["subor"], raw)
        if not listed:
            raise PackError("Nie je čo exportovať.")
        manifest = {"format": FORMAT, "verzia": VERSION, "vytvorene": created, "zdroj": source, "loterie": list(dict.fromkeys(e["hra"] for e in listed)), "modely": listed}
        z.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    return out.getvalue()


def read_pack(raw):
    """Overí celý balík v pamäti a vráti (zdroj, vytvorené, siete). Na disk nič nezapisuje, mená z archívu sa ako cesty nepoužijú.
    Každá sieť je záznam z manifestu doplnený o `raw`. Pri akejkoľvek chybe PackError."""
    try:
        files = extract(raw)
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, NotImplementedError, RuntimeError):
        raise PackError("Súbor je poškodený alebo to nie je ZIP.") from None
    if MANIFEST not in files:
        raise PackError("Toto nie je balík modelov Orákula, chýba manifest.json.")
    try:
        o = json.loads(files[MANIFEST].decode("utf-8"))
    except ValueError:
        raise PackError("Súbor manifest.json sa nedá prečítať.") from None
    try:
        return check(o, files)
    except (KeyError, TypeError, AttributeError, IndexError):
        raise PackError("Súbor manifest.json nemá potrebné údaje.") from None


def extract(raw):
    files, total = {}, 0
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            name = info.filename
            if ".." in name or name.startswith("/") or "\\" in name or ":" in name:
                raise PackError("Balík obsahuje nebezpečnú cestu k súboru.")
            if info.is_dir():
                if name == "modely/":
                    continue
                raise PackError("Balík obsahuje neznámy priečinok.")
            if name != MANIFEST and not NAME.fullmatch(name):
                raise PackError("Balík obsahuje neznámy súbor.")
            if name in files:
                raise PackError("Súbor je v balíku dvakrát.")
            if len(files) >= MAX_ENTRIES:
                raise PackError("Balík má priveľa súborov.")
            limit = MAX_MANIFEST if name == MANIFEST else MAX_FILE
            # Veľkosť v hlavičke môže klamať, preto sa číta najviac o bajt cez hranicu.
            with z.open(info) as f:
                data = f.read(limit + 1)
            total += len(data)
            if len(data) > limit or total > MAX_TOTAL:
                raise PackError("Balík je príliš veľký.")
            files[name] = data
    return files


def check(o, files):
    if o.get("format") != FORMAT:
        raise PackError("Toto nie je balík modelov Orákula.")
    v = o.get("verzia", -1)
    if type(v) is not int or v < 1:
        raise PackError("Balík má neznámu verziu formátu.")
    if v > VERSION:
        raise PackError("Balík je z novšej verzie, najprv aktualizuj program.")
    if not o["modely"]:
        raise PackError("Balík neobsahuje žiadnu sieť.")
    out, used = [], set()
    for m in o["modely"]:
        game, part = m["hra"], m["cast"]
        if game not in GAMES:
            raise PackError("Balík obsahuje hru, ktorú táto verzia nepozná.")
        name = GAMES[game][0]
        if type(part) is not int or not 0 <= part < len(GAMES[game][1]):
            raise PackError(f"{name} nemá časť, pre ktorú je sieť v balíku.")
        file = f"modely/{game}-{part}.ork5"
        if m["subor"] != file:
            raise PackError(f"{name}: manifest ukazuje na nesprávny súbor.")
        if file in used:
            raise PackError(f"{name} je v manifeste dvakrát.")
        used.add(file)
        if file not in files:
            raise PackError(f"{name}: súbor siete v balíku chýba.")
        raw = files[file]
        if m["velkost"] != len(raw) or str(m["sha256"]).lower() != sha(raw):
            raise PackError(f"{name}: odtlačok SHA-256 nesedí, súbor je poškodený alebo zmenený.")
        pool, pick = GAMES[game][1][part]
        wrong = PackError(f"{name}: sieť je pre iné osudie, než má hra dnes ({pick} z {pool}).")
        a = m["architektura"]
        if a.get("format") != "ORK5" or list(a["osudie"]) != [pool, pick]:
            raise wrong
        try:
            real = describe(raw)
        except (ValueError, KeyError, IndexError, UnicodeDecodeError, RuntimeError) as e:
            raise PackError(f"{name}: sieť sa nedá načítať. {e}") from None
        if real["osudie"] != [pool, pick]:
            raise wrong
        if len(a["siete"]) != len(real["siete"]) or not all(same(x, y) for x, y in zip(a["siete"], real["siete"])) or a["parametre"] != real["parametre"]:
            raise PackError(f"{name}: architektúra v manifeste nesedí so súborom siete.")
        loss = m.get("strata") or {}
        for k in ("trening", "validacia"):
            if k in loss and not (isinstance(loss[k], (int, float)) and math.isfinite(loss[k]) and loss[k] >= 0):
                raise PackError(f"{name}: manifest má nezmyselnú chybu siete.")
        out.append({"hra": game, "cast": part, "raw": raw, "sha256": sha(raw), "velkost": len(raw), "architektura": real, "trenovane": str(m.get("trenovane", ""))[:40], "trenovanePo": str(m.get("trenovanePo", ""))[:40],
                    "epochy": max(0, int(m.get("epochy", 0))), "seed": m.get("seed"), "popis": str(m.get("popis", ""))[:120], "trening": loss.get("trening"), "validacia": loss.get("validacia"), "nahoda": math.log(pool)})
    for name in files:
        if name != MANIFEST and name not in used:
            raise PackError("V balíku je súbor, o ktorom manifest nevie.")
    return str(o.get("zdroj", ""))[:120], str(o.get("vytvorene", ""))[:40], out
