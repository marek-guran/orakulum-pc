"""Balík sietí (Import / Export modelov): ten istý ZIP číta telefón aj počítač a zlý balík nič nezmení."""
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from orakulum_pc import pack
from orakulum_pc.desk import Desk
from orakulum_pc.net import Data, Drum, read
from orakulum_pc.page import Page

HERE = Path(__file__).parent / "vzorka"
SAMPLE = (HERE / "balik.zip").read_bytes()


def changed(files=None, manifest=None):
    """Vzorka s upravenými súbormi alebo manifestom."""
    with zipfile.ZipFile(io.BytesIO(SAMPLE)) as z:
        got = {n: z.read(n) for n in z.namelist()}
    if manifest:
        o = json.loads(got[pack.MANIFEST])
        manifest(o)
        got[pack.MANIFEST] = json.dumps(o).encode()
    if files:
        files(got)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, b in got.items():
            z.writestr(n, b)
    return out.getvalue()


def refused(raw, text):
    with pytest.raises(pack.PackError, match=text):
        pack.read_pack(raw)


@pytest.fixture
def desk(tmp_path):
    d = Desk(tmp_path)
    yield d
    d.close()


def state(root):
    """Všetko okrem knižnice sietí: telefóny, práce, nastavenie."""
    return {str(f.relative_to(root)): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file() and "modely" not in f.relative_to(root).parts}


def test_pack_from_phone_gives_the_same_scores():
    want = json.loads((HERE / "balik.json").read_text())["modely"]
    _, _, models = pack.read_pack(SAMPLE)
    assert [f"{m['hra']}-{m['cast']}" for m in models] == [w["kluc"] for w in want]
    for m, w in zip(models, want):
        (net,) = read(m["raw"])
        with torch.inference_mode():
            got = net.eval()(Data(w["tahy"], drum=net.drum, seen=w["od"]), torch.tensor([len(w["tahy"])])).numpy()[0]
        # Telefón skóre centruje, počítač nie; na poradí ani na pravdepodobnostiach posun nič nemení.
        phone = np.array(w["skore"])
        assert np.abs(got - got.mean() - (phone - phone.mean())).max() < 1e-4, w["kluc"]


def test_broken_file_is_refused():
    refused(b"toto nie je zip", "poškodený")
    refused(SAMPLE[: len(SAMPLE) // 2], "poškodený")
    refused(changed(files=lambda f: f.pop(pack.MANIFEST)), "chýba manifest")
    refused(changed(files=lambda f: f.update({pack.MANIFEST: b"{"})), "nedá prečítať")


def test_wrong_manifest_is_refused():
    refused(changed(manifest=lambda o: o.update(format="nieco-ine")), "nie je balík")
    refused(changed(manifest=lambda o: o.update(verzia=pack.VERSION + 1)), "novšej verzie")
    refused(changed(manifest=lambda o: o.update(verzia="1")), "neznámu verziu")
    refused(changed(manifest=lambda o: o.pop("modely")), "potrebné údaje")
    refused(changed(manifest=lambda o: o.update(modely=[])), "žiadnu sieť")
    refused(changed(manifest=lambda o: o["modely"][0].update(hra="sportka")), "nepozná")
    refused(changed(manifest=lambda o: o["modely"][0].update(cast=1)), "nemá časť")


def test_wrong_hash_or_changed_net_is_refused():
    with pytest.raises(pack.PackError):
        pack.read_pack(changed(manifest=lambda o: o["modely"][0].update(sha256="0" * 64)))

    def flip(f):
        name = next(n for n in f if n != pack.MANIFEST)
        f[name] = f[name][:-1] + bytes([f[name][-1] ^ 1])

    with pytest.raises(pack.PackError):
        pack.read_pack(changed(files=flip))


@pytest.mark.parametrize("name", ["../von.ork5", "/etc/von.ork5", "modely/../../von.ork5", "modely\\von.ork5", "c:von.ork5", "nieco.txt", "modely/hra-2.ork5"])
def test_paths_out_of_the_folder_are_refused(name):
    with pytest.raises(pack.PackError):
        pack.read_pack(changed(files=lambda f: f.update({name: b"x"})))


def test_too_big_pack_is_refused():
    refused(changed(files=lambda f: f.update({pack.MANIFEST: b" " * (pack.MAX_MANIFEST + 1)})), "príliš veľký")


def test_import_changes_networks_and_nothing_else(desk, tmp_path):
    before = state(tmp_path)
    assert all("povod" not in m for m in desk.models())
    names = desk.import_models(SAMPLE)
    assert len(names) == 3 and state(tmp_path) == before
    got = {m["kluc"]: m for m in desk.models()}
    assert got["loto5z35-0"]["povod"] == "importovaná zo súboru" and "povod" not in got["euromiliony-0"]
    assert not (tmp_path / "modely-zaloha").exists()
    # Export dá balík, ktorý sa dá znova prijať a nesie tie isté siete.
    _, _, again = pack.read_pack(desk.export_models())
    assert {m["sha256"] for m in again} == {m["sha256"] for m in pack.read_pack(SAMPLE)[2]}
    desk.drop_model("loto5z35-0")
    assert "povod" not in {m["kluc"]: m for m in desk.models()}["loto5z35-0"] and not (tmp_path / "modely" / "loto5z35-0.ork5").exists()
    assert state(tmp_path) == before


def test_bad_pack_changes_nothing_and_failure_rolls_back(desk, tmp_path, monkeypatch):
    desk.import_models(SAMPLE)
    shelf = lambda: {f.name: f.read_bytes() for f in sorted((tmp_path / "modely").iterdir())}
    before, rest = shelf(), state(tmp_path)
    with pytest.raises(pack.PackError):
        desk.import_models(changed(manifest=lambda o: o["modely"][0].update(sha256="0" * 64)))
    assert shelf() == before
    # Zlyhanie až po zápise: sieť sa po uložení nedá použiť. Musí sa vrátiť záloha.
    _, _, models = pack.read_pack(SAMPLE)
    one = pack.write_pack([models[1] | {"popis": "iná"}], "test", "2026-12-31T00:00:00Z")

    def fail(raw):
        raise pack.PackError("Sieť dáva nezmyselné skóre.")

    monkeypatch.setattr(desk, "probe", fail)
    with pytest.raises(pack.PackError, match="pôvodné siete ostali bez zmeny"):
        desk.import_models(one)
    assert shelf() == before and state(tmp_path) == rest and not (tmp_path / "modely-zaloha").exists()


def test_page_exports_and_imports_only_with_the_key(desk):
    page = Page(desk, 0)
    threading.Thread(target=page.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{page.server_address[1]}"

    def ask(path, body=None, key=page.token):
        r = urllib.request.Request(base + path, data=body, headers={"X-Kluc": key, "Content-Type": "application/zip"})
        try:
            with urllib.request.urlopen(r, timeout=30) as a:
                return a.status, a.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert ask("/modely/import", SAMPLE, key="zly")[0] in (403, 404)
        code, text = ask("/modely/import", b"nic")
        assert code == 422 and "poškodený" in text.decode()
        code, text = ask("/modely/import", SAMPLE)
        assert code == 200 and len(json.loads(text)["prijate"]) == 3
        assert ask("/modely/export", key="zly")[0] in (403, 404)
        code, raw = ask("/modely/export")
        assert code == 200 and len(pack.read_pack(raw)[2]) == 3
    finally:
        page.shutdown()
        page.server_close()


def test_library_net_joins_the_start_of_a_job():
    from orakulum_pc import learn
    import random
    r = random.Random(3)
    draws = [sum(1 << i for i in r.sample(range(35), 5)) for _ in range(300)]
    _, _, models = pack.read_pack(SAMPLE)
    five = next(m["raw"] for m in models if m["hra"] == "loto5z35")
    other = next(m["raw"] for m in models if m["hra"] == "loto")
    task = {"tahy": draws, "casti": [50, 200, 200, 300], "velkost": "svizna", "sekundy": 30, "seed": 7, "osudie": [35, 5, 50, 1], "od": None}
    assert len(learn.Search(task, five, "cpu", more=five).start) == 2
    assert len(learn.Search(task, five, "cpu", more=other).start) == 1


def test_number_written_differently_is_the_same_architecture():
    """Telefón píše 5.0E-4, počítač 0.0005. Je to tá istá sieť."""
    def other(o):
        o["modely"][0]["architektura"]["siete"] = [s.replace(";0.002;", ";2.0E-3;") for s in o["modely"][0]["architektura"]["siete"]]

    assert ";2.0E-3;" in json.dumps(json.loads(zipfile.ZipFile(io.BytesIO(changed(manifest=other))).read(pack.MANIFEST)))
    assert len(pack.read_pack(changed(manifest=other))[2]) == 3
    refused(changed(manifest=lambda o: o["modely"][0]["architektura"].update(siete=["MLP;8;1;3;0.2;0.002;0.05;63;5"])), "architektúra")


def test_pack_written_by_pc_holds_the_same_nets():
    """balik-pc.zip je vzorka zapísaná počítačom, telefón ju číta v ModelPackTest."""
    _, _, mine = pack.read_pack((HERE / "balik-pc.zip").read_bytes())
    assert [m["sha256"] for m in mine] == [m["sha256"] for m in pack.read_pack(SAMPLE)[2]]
