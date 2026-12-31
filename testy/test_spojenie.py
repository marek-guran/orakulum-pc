import base64
import json
import os
import random
import socket
import threading
import time

import pytest

from orakulum_pc import learn, link
from orakulum_pc.desk import Desk, check
from orakulum_pc.net import Config, Drum, Net, read, write


def draws(n=600, seed=1):
    r = random.Random(seed)
    return [sum(1 << i for i in r.sample(range(35), 5)) for _ in range(n)]


def job(seconds=30, **k):
    return {"typ": "praca", "id": os.urandom(8).hex(), "tahy": draws(), "casti": [50, 400, 400, 600], "velkost": "svizna", "sekundy": seconds, "seed": 7} | k


@pytest.fixture
def pc(tmp_path, monkeypatch):
    monkeypatch.setitem(learn.SIZES, "svizna", ((8,), (2,), (2,)))
    monkeypatch.setitem(learn.FEW, "svizna", ((8,), (2,), (2,)))
    desk = Desk(tmp_path)
    server = link.Server(desk, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield desk, server.server_address[1], tmp_path
    desk.close()
    server.shutdown()
    server.server_close()


def connect(port, hello, root):
    s = socket.create_connection(("127.0.0.1", port), 5)
    a = os.urandom(16)
    link.send_frame(s, json.dumps({"v": 1, "a": base64.b64encode(a).decode()} | hello).encode())
    back = json.loads(link.recv_frame(s, 4096))
    if "chyba" in back:
        return back
    return link.Channel(s, root(back), a, base64.b64decode(back["b"]), False)


def pair(desk, port, code=None):
    ch = connect(port, {"par": True}, lambda b: link.code_key(code or desk.pairing.current(), base64.b64decode(b["sol"])))
    ch.send({"typ": "par", "meno": "Skúšobný telefón"})
    return ch.recv()[0]


def session(port, p):
    return connect(port, {"kto": p["kto"]}, lambda b: bytes.fromhex(p["tajne"]))


def ask(ch, head, body=b""):
    ch.send(head, body)
    return ch.recv()


def until(ch, state, limit=60):
    end = time.time() + limit
    while time.time() < end:
        got = ask(ch, {"typ": "stav"})[0]["praca"]
        if got["stav"] == state:
            return got
        time.sleep(0.1)
    raise AssertionError(got)


def test_wrong_code_is_refused_and_code_changes_after_five_tries(pc):
    desk, port, _ = pc
    code = desk.pairing.current()
    for _ in range(5):
        with pytest.raises((ConnectionError, OSError)):
            pair(desk, port, "AAAAAAAA")
    assert desk.pairing.current() != code and not desk.state["telefony"]


def test_code_works_once(pc):
    desk, port, _ = pc
    code = desk.pairing.current()
    pair(desk, port)
    assert desk.pairing.current() != code
    with pytest.raises((ConnectionError, OSError)):
        pair(desk, port, code)


def test_unknown_phone_and_wrong_secret(pc):
    desk, port, _ = pc
    p = pair(desk, port)
    assert session(port, {"kto": "nikto", "tajne": "00" * 32})["chyba"] == "nesparovany"
    ch = session(port, p | {"tajne": "00" * 32})
    with pytest.raises((ConnectionError, OSError)):
        ask(ch, {"typ": "stav"})
    desk.forget(p["kto"])
    assert session(port, p)["chyba"] == "nesparovany"


def test_training_survives_lost_connection_and_model_can_be_sent_again(pc):
    desk, port, _ = pc
    p = pair(desk, port)
    start = write([Net(Config(width=8))])
    work = job()
    ch = session(port, p)
    ask(ch, work, start)
    ch.sock.close()  # telefón zmizol uprostred učenia
    ch = session(port, p)
    ask(ch, work, start)  # to isté zadanie druhý raz nič nezačne odznova
    assert len(desk.jobs) == 1
    until(ch, "bezi")
    time.sleep(1.5)
    ask(ch, {"typ": "koniec", "id": work["id"]})
    got = until(ch, "hotovo")
    assert not got["dorucene"] and got["poslanie"] == 1
    head, raw = ask(ch, {"typ": "model", "id": work["id"]})
    assert read(raw) and head["sha"] == __import__("hashlib").sha256(raw).hexdigest()
    ch.sock.close()  # výpadok pred potvrdením: sieť ostáva nedoručená
    assert not desk.jobs[work["id"]]["dorucene"]
    ch = session(port, p)
    assert ask(ch, {"typ": "model", "id": work["id"]})[1] == raw
    assert ask(ch, {"typ": "prijate", "id": work["id"], "poslanie": 1})[0]["praca"]["dorucene"]
    desk.resend(work["id"])
    again = ask(ch, {"typ": "stav"})[0]["praca"]
    assert not again["dorucene"] and again["poslanie"] == 2
    # Oneskorené potvrdenie prvého poslania druhé nezruší.
    assert not ask(ch, {"typ": "prijate", "id": work["id"], "poslanie": 1})[0]["praca"]["dorucene"]


def test_restart_of_pc_continues(pc):
    desk, port, root = pc
    p = pair(desk, port)
    ch = session(port, p)
    work = job(6)
    ask(ch, work, write([Net(Config(width=8))]))
    until(ch, "bezi")
    time.sleep(2)
    desk.close()
    time.sleep(1)
    second = Desk(root)
    try:
        assert second.phone(p["kto"])["tajne"] == p["tajne"]
        end = time.time() + 60
        while second.jobs[work["id"]]["stav"] != "hotovo" and time.time() < end:
            time.sleep(0.2)
        assert second.jobs[work["id"]]["stav"] == "hotovo"
        assert second.jobs[work["id"]]["vyskusane"] >= 1
    finally:
        second.close()


def test_other_phone_sees_nothing(pc):
    desk, port, _ = pc
    one, two = pair(desk, port), pair(desk, port)
    work = job()
    ask(session(port, one), work, write([Net(Config(width=8))]))
    ch = session(port, two)
    assert "praca" not in ask(ch, {"typ": "stav"})[0]
    assert ask(ch, {"typ": "model", "id": work["id"]})[0]["typ"] == "chyba"
    assert ask(ch, {"typ": "zrus", "id": work["id"]})[0]["typ"] == "chyba"


@pytest.mark.parametrize("bad", [{"id": "../../x"}, {"tahy": [3] * 600}, {"tahy": draws(100)}, {"casti": [50, 400, 300, 600]}, {"casti": [50, 400, 400, 601]}, {"velkost": "ina"}, {"sekundy": "veľa"}])
def test_nonsense_is_refused(bad):
    with pytest.raises((ValueError, TypeError)):
        check(job(**bad))


def loto(**k):
    r = random.Random(4)
    return job(tahy=[sum(1 << i for i in r.sample(range(49), 6)) for _ in range(300)], osudie=[49, 6, 50, 2], od=[i - i % 2 for i in range(300)], casti=[50, 240, 240, 300], hra="LOTO", cast="hlavné čísla") | k


def test_another_game_comes_back_with_its_drum(pc):
    desk, port, _ = pc
    ch = session(port, pair(desk, port))
    drum = Drum(49, 6, 50, 2)
    work = loto(sekundy=30)
    assert "inej hre" in ask(ch, work, write([Net(Config(width=8))]))[0]["sprava"] and not desk.jobs
    head = ask(ch, work, write([Net(Config(width=8), drum=drum)]))[0]
    assert head["verzia"] and head["praca"]["hra"] == "LOTO"
    until(ch, "bezi")
    time.sleep(3)
    ask(ch, {"typ": "koniec", "id": work["id"]})
    until(ch, "hotovo")
    assert read(ask(ch, {"typ": "model", "id": work["id"]})[1])[0].drum == drum


@pytest.mark.parametrize("bad", [{"osudie": [99, 6, 50, 2]}, {"osudie": [48, 6, 50, 2]}, {"osudie": [49, 5, 50, 2]}, {"osudie": "x"}, {"od": [0] * 299}, {"od": list(range(1, 301))}, {"casti": [40, 240, 240, 300]}, {"casti": [50, 60, 60, 300]}])
def test_nonsense_about_another_game_is_refused(bad):
    assert check(loto())["osudie"] == [49, 6, 50, 2]
    with pytest.raises((ValueError, TypeError)):
        check(loto(**bad))


def test_draws_after_the_stop_part_never_change_training():
    """Počítač pozná len ťahy po koniec zastavovacej časti; telefón ďalšie ani nepošle."""
    from orakulum_pc.net import Data
    import torch
    d = draws(300)
    a, b = Data(d), Data(d[:200])
    assert torch.equal(a.x[:201], b.x) and torch.equal(a.pairs[:201], b.pairs)
