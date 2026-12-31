"""Rovnaké váhy musia dať na počítači aj v telefóne rovnaké skóre. Vzorku píše PcTest v :core."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from orakulum_pc.net import FIVE, Config, Data, Drum, Net, read, write

HERE = Path(__file__).parent / "vzorka"


def test_same_scores_as_phone():
    raw = (HERE / "siete.ork5").read_bytes()
    want = json.loads((HERE / "skore.json").read_text())
    data, at = Data(want["tahy"]), torch.tensor(want["kde"])
    for net, scores in zip(read(raw), want["skore"], strict=True):
        with torch.inference_mode():
            got = net.eval()(data, at).numpy()
        assert np.abs(got - np.array(scores)).max() < 1e-4, net.config


@pytest.mark.parametrize("name", ["loto", "van", "powerball"])
def test_other_games_match_phone(name):
    want = json.loads((HERE / f"{name}.json").read_text())
    drum = Drum(*want["osudie"])
    data, at = Data(want["tahy"], drum=drum, seen=want["od"]), torch.tensor(want["kde"])
    for net, scores in zip(read((HERE / f"{name}.ork5").read_bytes()), want["skore"], strict=True):
        assert net.drum == drum
        with torch.inference_mode():
            assert np.abs(net.eval()(data, at).numpy() - np.array(scores)).max() < 1e-4, net.config


def test_second_draw_never_sees_the_first():
    """Tip pre LOTO vzniká pred oboma ťahmi, preto druhý ťah nesmie prezradiť nič o prvom."""
    want = json.loads((HERE / "loto.json").read_text())
    masks, drum = want["tahy"], Drum(*want["osudie"])
    other = masks[:]
    other[100] = masks[0]
    a, b, ts = Data(masks, drum=drum, seen=want["od"]), Data(other, drum=drum, seen=want["od"]), torch.tensor([100, 101])
    assert torch.equal(a.x[ts], b.x[ts]) and torch.equal(a.pairs[ts], b.pairs[ts]) and torch.equal(a.past(ts, 9), b.past(ts, 9))
    assert not torch.equal(a.x[102], b.x[102])


@pytest.mark.parametrize("name", ["siete", "loto", "powerball"])
def test_file_survives_round_trip(name):
    raw = (HERE / f"{name}.ork5").read_bytes()
    assert write(read(raw)) == raw
    again = write(read(raw))
    assert [n.config for n in read(again)] == [n.config for n in read(raw)]
    assert all(torch.equal(a, b) for x, y in zip(read(raw), read(again)) for a, b in zip(x.parameters(), y.parameters()))


def test_float_text_is_readable_for_phone():
    c = Config(lr=1e-4, dropout=0.35, layers=2)
    assert Config.decode(c.encode()) == c and len(c.encode().split(";")) == 10


def test_big_net_has_expected_size():
    assert Net(Config(width=256, heads=8, layers=8)).size < 7_000_000


@pytest.mark.parametrize("kind", ["TRANSFORMER", "GRU", "MLP"])
def test_group_counts_like_single_nets(kind):
    r = random.Random(2)
    data = Data([sum(1 << i for i in r.sample(range(35), 5)) for _ in range(120)])
    group = Net(*(Config(kind, 12, 2, 9, seed=i, inputs=inputs, layers=2 if kind == "TRANSFORMER" else 1) for i, inputs in enumerate((63, 31, 47, 62)))).eval()
    ts = torch.randint(0, 121, (4, 7))
    with torch.no_grad():
        together = group(data, ts)
        for i, n in enumerate(read(write([group]))):
            assert n.config == group.configs[i]
            assert torch.allclose(n.eval()(data, ts[i]), together[i], atol=1e-5)
