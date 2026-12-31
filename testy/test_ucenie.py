"""Počítač sa má naozaj učiť, nenájsť nič v náhode a nikdy neposlať sieť, ktorá sa učiť nestihla."""
import math
import os
import random
import threading

import pytest
import torch

from orakulum_pc import learn
from orakulum_pc.desk import Desk
from orakulum_pc.net import FIVE, Config, Data, Drum, Net, fits_phone, read, write


def draws(n, seed=1, favourite=1.0):
    """Čísla 1 až 5 majú [favourite]-násobnú váhu."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        left = {i: favourite if i < 5 else 1.0 for i in range(35)}
        for _ in range(5):
            left.pop(r.choices(list(left), list(left.values()))[0])
        out.append(sum(1 << i for i in range(35) if i not in left))
    return out


def job(size="svizna"):
    return {"tahy": draws(400), "casti": [50, 300, 300, 400], "velkost": size, "seed": 7}


START = write([Net(Config(width=8))])


@pytest.fixture
def small(monkeypatch):
    for size in learn.SIZES:
        monkeypatch.setitem(learn.SIZES, size, ((8,), (2,), (2,)))
        monkeypatch.setitem(learn.FEW, size, ((8,), (2,), (2,)))
    monkeypatch.setattr(learn, "STUDENT", ((8,), (1,), 2))


@pytest.mark.parametrize("kind", ["TRANSFORMER", "GRU", "MLP"])
def test_finds_bias_and_nothing_in_chance(kind):
    first, stop, test = torch.arange(50, 900), torch.arange(900, 1100), torch.arange(1100, 1500)
    for favourite, found in ((3.0, True), (1.0, False)):
        data = Data(draws(1500, 5, favourite))
        torch.manual_seed(3)
        net = Net(Config(kind, 16, 2, 6, lr=4e-3))
        learn.train(net, data, first, stop, 8, 3)
        gain = FIVE.chance - learn.losses(net, data, test)[0]
        assert gain > 0.03 if found else gain < 0.01, (kind, favourite, gain)


def test_short_history_gets_small_nets():
    for size in learn.SIZES:
        for turn in range(40):
            a, b = learn.candidate(size, 3, turn, few=True), learn.candidate(size, 3, turn)
            assert a.width <= 48 < b.width or size == "svizna" and a.width <= 12 < b.width
            assert a.dropout >= 0.3 and fits_phone(a) and Net(a, drum=Drum(33, 7)).size < 200_000


def test_single_ball_drum_learns(small):
    """Powerball: z desiatich guľôčok jedna, história krátka."""
    r = random.Random(3)
    masks = [1 << (0 if r.random() < 0.6 else r.randrange(10)) for _ in range(400)]
    drum = Drum(10, 1, 20)
    turns = iter([1, 1, 1, 0])
    s = learn.Search({"tahy": masks, "osudie": [10, 1, 20, 1], "od": None, "casti": [20, 320, 320, 400], "velkost": "velka", "seed": 2}, write([Net(Config(width=8), drum=drum)]), "cpu", on=lambda **k: None)
    loss, raw = s.run(lambda: next(turns))
    assert s.few and read(raw)[0].drum == drum and loss < drum.chance - 0.2


def test_unfinished_epoch_does_not_count():
    data = Data(job()["tahy"])
    net = Net(Config(width=8))
    calls = iter([True, True, False])
    assert learn.train(net, data, torch.arange(50, 300), torch.arange(300, 400), 5, 2, go=lambda: next(calls)) == [math.inf]


def test_steps_match_adamw():
    """Vlastný krok učenia dáva pre každú sieť to isté ako orezanie a AdamW z PyTorchu."""
    cs = [Config(width=8, lr=lr, decay=decay, seed=i) for i, (lr, decay) in enumerate(((1e-3, 0.4), (3e-2, 0.02)))]
    group = Net(*cs)
    steps, alone = learn.Steps(group, 0.5), []
    for i, c in enumerate(cs):
        n = group.pick([i])
        marks, w = n.marks() > 0, n.flat.detach()[0]
        parts = [torch.nn.Parameter(w[marks]), torch.nn.Parameter(w[~marks])]
        alone.append((marks, parts, torch.optim.AdamW([{"params": parts[:1], "weight_decay": c.decay}, {"params": parts[1:], "weight_decay": 0}], lr=1), c))
    g = torch.Generator().manual_seed(1)
    for at in range(60):
        # Raz sa orezáva, raz nie.
        grad = torch.randn(group.flat.shape, generator=g) * (1.0 if at % 2 else 1e-4)
        group.flat.grad = grad.clone()
        steps.step()
        for i, (marks, parts, opt, c) in enumerate(alone):
            parts[0].grad, parts[1].grad = grad[i][marks].clone(), grad[i][~marks].clone()
            torch.nn.utils.clip_grad_norm_(parts, 1.0)
            for q in opt.param_groups:
                q["lr"] = c.lr * 0.5 * min(1.0, (at + 1) / 40)
            opt.step()
    for i, (marks, parts, _, _) in enumerate(alone):
        assert torch.allclose(group.flat[i][marks], parts[0], atol=2e-6) and torch.allclose(group.flat[i][~marks], parts[1], atol=2e-6)


@pytest.mark.parametrize("kind", ["TRANSFORMER", "GRU", "MLP"])
def test_nets_learned_together_do_not_affect_each_other(kind):
    """Každá sieť zo skupiny musí skončiť rovnako, ako keby sa učila sama, aj keď iné skončia skôr."""
    data, first, stop = Data(draws(500, 5, 3.0)), torch.arange(50, 400), torch.arange(400, 500)
    cs = [Config(kind, 8, 2, 4, dropout=0.0, lr=lr, inputs=inputs, seed=i) for i, (lr, inputs) in enumerate(((1e-3, 63), (3e-2, 31), (6e-3, 62)))]
    group, curves = Net(*cs), []
    best = learn.train(group, data, first, stop, 9, 2, on=lambda k: curves.append(len(k)))
    lengths = []
    for i, c in enumerate(cs):
        net, own = Net(c), []
        assert learn.train(net, data, first, stop, 9, 2, on=lambda k: own.append(len(k)))[0] == pytest.approx(best[i], abs=2e-4)
        lengths.append(own[-1])
        assert learn.losses(net, data, stop)[0] == pytest.approx(learn.losses(group.pick([i]), data, stop)[0], abs=2e-4)
    assert len(set(lengths)) > 1, "Siete mali skončiť v rôznych epochách."


@pytest.mark.parametrize("size", ["velka", "obrovska"])
def test_group_search_keeps_the_right_nets(small, monkeypatch, size):
    """Uložená chyba patrí práve tým váham, pri ktorých je zapísaná, aj po prenose do siete pre telefón."""
    monkeypatch.setattr(learn, "room", lambda c, device, drum: 3)
    monkeypatch.setattr(learn, "fits_phone", lambda c: size != "obrovska")
    turns, seen = iter([1, 1, 0]), []
    s = learn.Search(job(size), START, "cpu", on=lambda **k: seen.append(k))
    loss, raw = s.run(lambda: next(turns))
    assert s.tried == 4 and len(s.kept) == 3
    for loss, raw in s.kept:
        assert learn.losses(read(raw)[0], s.data, s.stop)[0] == pytest.approx(loss, abs=1e-5)
    assert any(k.get("uloha") == "2. až 4. sieť naraz" for k in seen)
    assert next(k["sampion"] for k in seen if "sampion" in k) == pytest.approx(learn.losses(read(START)[0], s.data, s.stop)[0], abs=1e-5)


def test_group_that_does_not_fit_gets_smaller(small, monkeypatch):
    monkeypatch.setattr(learn, "room", lambda c, device, drum: 100)
    turns, sizes, real = iter([1, 1, 1, 0]), [], learn.train

    def train(net, *a, **k):
        sizes.append(len(net.configs))
        if sizes[-1] > 4:
            raise torch.cuda.OutOfMemoryError("plná")
        return real(net, *a, **k)

    monkeypatch.setattr(learn, "train", train)
    s = learn.Search(job(), START, "cpu", tried=1)
    assert s.run(lambda: next(turns)) and sizes == [16, 8, 4] and s.tried == 5


def test_untrained_student_of_huge_net_is_not_a_result(small, monkeypatch):
    """Obrovskej sieti dôjde čas a menšia sa od nej už nestihne nič naučiť."""
    monkeypatch.setattr(learn, "fits_phone", lambda c: False)
    alive, seen = [True], []
    s = learn.Search(job("obrovska"), START, "cpu", tried=1, go=lambda: alive[0], on=lambda **k: seen.append(k))
    real = learn.train

    def train(net, *a, teacher=None, **k):
        if teacher is not None:
            alive[0] = False
        return real(net, *a, teacher=teacher, **k)

    monkeypatch.setattr(learn, "train", train)
    assert s.run(lambda: 1) is None and s.tried == 1 and not s.kept
    assert any("Prenášam" in k.get("uloha", "") for k in seen)


def test_diverged_net_is_skipped_and_curve_stays_readable(small, monkeypatch):
    monkeypatch.setattr(learn, "losses", lambda *a: [math.nan])
    curves, turns = [], iter([1, 1, 0])
    s = learn.Search(job(), START, "cpu", tried=1, on=lambda **k: curves.append(k.get("krivka")))
    assert s.run(lambda: next(turns)) is None
    assert s.tried == 3 and not any(curves)


def test_full_card_does_not_block_the_end(small, monkeypatch):
    alive = [True]
    s = learn.Search(job(), START, "cpu", tried=1, go=lambda: alive[0], on=lambda **k: None)

    def full():
        alive[0] = s.tried < 5
        raise torch.cuda.OutOfMemoryError("plná")

    monkeypatch.setattr(s, "one", full)
    done = threading.Thread(target=s.run, args=(lambda: 1,), daemon=True)
    done.start()
    done.join(10)
    assert not done.is_alive() and s.tried <= 7


def test_cancel_just_before_start_stays_cancelled(small, tmp_path, monkeypatch):
    # Pracovné vlákno sa vypne, aby sa dala chvíľa medzi výberom a začiatkom práce zopakovať presne.
    monkeypatch.setattr(Desk, "work", lambda self: None)
    desk = Desk(tmp_path)
    work = {"typ": "praca", "id": os.urandom(8).hex(), "sekundy": 30} | job()
    desk.answer({"id": "t"}, work, START)
    desk.cancel(work["id"])
    desk.do(work["id"])
    assert desk.jobs[work["id"]]["stav"] == "zrusene"


def test_net_saved_twice_by_power_cut_counts_once(small, tmp_path, monkeypatch):
    monkeypatch.setattr(Desk, "work", lambda self: None)
    desk = Desk(tmp_path)
    work = {"typ": "praca", "id": os.urandom(8).hex(), "sekundy": 30} | job()
    desk.answer({"id": "t"}, work, START)
    for name in ("nova", "najlepsia"):
        (desk.path(work["id"]) / f"{name}-0-3.5.ork5").write_bytes(START)
    got = []
    monkeypatch.setattr(learn.Search, "run", lambda self, left: got.extend(self.kept))
    desk.do(work["id"])
    assert got == [(3.5, START)]


def test_known_net_never_comes_back_worse_than_it_started():
    """Dotrénovanie: chyba pred učením je nultá epocha. Keď učenie nepomôže, vrátia sa pôvodné váhy."""
    data, first, stop = Data(draws(400)), torch.arange(50, 300), torch.arange(300, 400)
    net = Net(Config("MLP", 16, 1, 6, 0.0, 0.5, 0.0, seed=3))  # s takýmto krokom sa sieť len kazí
    was, start = net.flat.detach().clone(), learn.losses(net, data, stop)[0]
    best = learn.train(net, data, first, stop, 6, 2, known=True)
    assert best[0] <= start + 1e-6
    assert abs(learn.losses(net, data, stop)[0] - best[0]) < 1e-5
    if best[0] == pytest.approx(start, abs=1e-6):
        assert torch.equal(net.flat.detach(), was)


def test_memorising_stops_early_and_best_weights_return():
    """Veľká sieť na krátkej náhodnej histórii sa učí naspamäť: nesmie dobehnúť všetky epochy a platí jej najlepšia epocha."""
    data, first, stop = Data(draws(260, seed=5)), torch.arange(50, 130), torch.arange(130, 260)
    net, curve = Net(Config("MLP", 64, 1, 8, 0.0, 3e-3, 0.0, seed=4)), []
    best = learn.train(net, data, first, stop, 200, 200, on=lambda c: curve.__setitem__(slice(None), c))
    assert len(curve) < 200, "učenie naspamäť sa má zastaviť samo"
    assert best[0] == pytest.approx(min(v for _, v in curve), abs=1e-6)
    assert abs(learn.losses(net, data, stop)[0] - best[0]) < 1e-5
    assert curve[-1][0] < curve[0][0] and curve[-1][1] > best[0]
