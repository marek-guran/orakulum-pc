"""Vstupy, siete a súbor modelu. Všetko musí počítať to isté čo :core v telefóne, stráži to testy/test_zhoda.py."""
import io
import math
import struct
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = 6
PAIRS_BIT = 5
MAGIC = 0x4F524B35
KINDS = ("TRANSFORMER", "GRU", "MLP")
# Väčšiu sieť telefón neprijme. Rovnaké hranice má ModelConfig.MAX_… v :core.
MAX_WIDTH, MAX_LAYERS, MAX_SEQ, MAX_PARAMS = 256, 8, 40, 7_000_000


@dataclass(frozen=True)
class Drum:
    """Osudie hry: z [pool] guľôčok sa v jednom ťahu vyberie [pick]. Prvých [warmup] ťahov slúži len na rozbeh vstupov, [rounds] je počet ťahov v jednom žrebovaní."""
    pool: int = 35
    pick: int = 5
    warmup: int = 50
    rounds: int = 1

    def __post_init__(self):
        if any(type(v) is not int for v in (self.pool, self.pick, self.warmup, self.rounds)) or not (2 <= self.pool <= 62 and 1 <= self.pick < self.pool and 0 <= self.warmup <= 500 and 1 <= self.rounds <= 4):
            raise ValueError("Neznáme osudie.")

    @property
    def chance(self):
        """Chyba rovnomernej náhody."""
        return math.log(self.pool)


FIVE = Drum()


@dataclass(frozen=True)
class Config:
    kind: str = "TRANSFORMER"
    width: int = 16
    heads: int = 2
    seq: int = 12
    dropout: float = 0.2
    lr: float = 2e-3
    decay: float = 0.05
    inputs: int = 63
    seed: int = 35
    layers: int = 1

    @property
    def hidden(self):
        """Šírka pamäte, ktorou Transformer číta minulé ťahy čísla."""
        return max(4, self.width // 2)

    @property
    def shape(self):
        return self.kind, self.width, self.heads, self.seq, self.layers

    def encode(self):
        s = f"{self.kind};{self.width};{self.heads};{self.seq};{self.dropout!r};{self.lr!r};{self.decay!r};{self.inputs};{self.seed}"
        return s if self.layers == 1 else f"{s};{self.layers}"

    @staticmethod
    def decode(s):
        p = s.split(";")
        c = Config(p[0], int(p[1]), int(p[2]), int(p[3]), float(p[4]), float(p[5]), float(p[6]), int(p[7]), int(p[8]), int(p[9]) if len(p) > 9 else 1)
        ok = (c.kind in KINDS and 1 <= c.width <= 4096 and 1 <= c.heads <= 64 and c.width % c.heads == 0 and 1 <= c.seq <= 200
              and 0 <= c.dropout < 1 and 0 < c.lr < 1 and 0 <= c.decay < 10 and 1 <= c.layers <= 64)
        if not ok or (c.kind != "TRANSFORMER" and c.layers != 1):
            raise ValueError("Nezmyselné nastavenie siete.")
        return c

    def describe(self):
        name = {"TRANSFORMER": "Transformer", "GRU": "GRU", "MLP": "MLP"}[self.kind]
        return f"{name}, šírka {self.width}" + (f", vrstiev {self.layers}" if self.layers > 1 else "")


class Data:
    """Vstupy pre každý ťah t vypočítané len z ťahov pred ním. Riadok T patrí ešte nevyžrebovanému ťahu.

    [seen][t] je, koľko ťahov smie riadok t poznať. Druhý ťah LOTA vidí to isté čo prvý, lebo tip vzniká pred oboma."""

    def __init__(self, masks, device="cpu", drum=FIVE, seen=None):
        n, pool = len(masks), drum.pool
        self.drum = drum
        seen = list(range(n)) if seen is None else list(seen)
        if len(seen) != n or any(not 0 <= s <= t or seen[s] != s for t, s in enumerate(seen)):
            raise ValueError("Žrebovania nejdú za sebou.")
        seen.append(n)
        drawn = ((np.asarray(masks, np.int64).reshape(n, 1) >> np.arange(pool)) & 1).astype(np.float64)
        p, p2 = drum.pick / pool, drum.pick * (drum.pick - 1) / (pool * (pool - 1))
        before = np.vstack([np.zeros((1, pool)), np.cumsum(drawn, 0)])
        t = np.arange(n + 1)
        x = np.zeros((n + 1, pool, FEATURES), np.float32)

        def z(count, size):
            s = np.maximum(size, 1)[:, None]
            return np.where(size[:, None] == 0, 0, (count - s * p) / np.sqrt(s * p * (1 - p)))

        x[:, :, 0] = z(before, t)
        for i, w in enumerate((10, 50, 200)):
            x[:, :, 1 + i] = z(before - before[np.maximum(t - w, 0)], np.minimum(t, w))
        pairs = np.zeros((n + 1, pool, pool), np.float32)
        count = np.zeros((pool, pool))
        last = np.full(pool, -1)
        for i in range(n + 1):
            gap = np.where(last < 0, i, i - 1 - last)
            x[i, :, 4] = np.log1p(gap) / math.log(pool / drum.pick) - 1
            # Pri jednom čísle z osudia spoločné výskyty nie sú.
            if i and p2:
                q = np.trunc(np.clip((count - i * p2) / math.sqrt(i * p2 * (1 - p2)), -3, 3).astype(np.float32) * np.float32(42))
                np.fill_diagonal(q, 0)
                pairs[i] = q / 42
                x[i, :, 5] = pairs[i] @ drawn[i - 1] / math.sqrt(drum.pick)
            if i < n:
                hit = drawn[i] > 0
                last[hit] = i
                count += np.outer(drawn[i], drawn[i])
        x, pairs = x[seen], pairs[seen]
        self.size = n
        self.x = torch.tensor(x, device=device)
        self.pairs = torch.tensor(pairs, device=device)
        self.known = torch.tensor(seen, device=device)
        # Pred prvým ťahom je prázdno; posun o PAD drží indexy nezáporné.
        self.pad = 200
        padded = np.vstack([np.zeros((self.pad, pool)), drawn])
        self.drawn = torch.tensor(padded.astype(np.float32), device=device)
        side = np.pad(padded, ((0, 0), (1, 1)))
        self.near = torch.tensor((side[:, :-2] + side[:, 2:] > 0).astype(np.float32), device=device)

    def past(self, ts, seq, near=False):
        """Posledných [seq] ťahov pred každým t, od najstaršieho: […, seq, čísla]. [near] hovorí, či padlo susedné číslo."""
        back = torch.arange(seq, 0, -1, device=ts.device)
        return (self.near if near else self.drawn)[self.known[ts][..., None] - back + self.pad]

    def target(self, ts):
        return self.drawn[ts + self.pad]


def layout(c: Config, drum: Drum = FIVE):
    """Váhy v poradí telefónu: (meno, riadky, stĺpce, začiatok). Číslo je stála hodnota, „w…“ náhodná s daným zosilnením."""
    def gru(inp, h):
        for n, start in (("z", -1.0), ("r", 0.0), ("h", 0.0)):
            yield f"gru.w{n}", inp + h, h, "w1"
            yield f"gru.b{n}", 1, h, start

    d, pool = c.width, drum.pool
    if c.kind == "MLP":
        return [("w1", pool * FEATURES, d, "w1"), ("b1", 1, d, 0.0), ("w2", d, pool, "w0.1"), ("b2", 1, pool, 0.0)]
    if c.kind == "GRU":
        return [*gru(pool, d), ("w", d, pool, "w0.1"), ("b", 1, pool, 0.0)]
    out = [*gru(2, c.hidden), ("embed", FEATURES + c.hidden, d, "w1"), ("number", pool, d, "w0.3")]
    for i in range(c.layers):
        out += [(f"{i}.{n}", r, k, v) for n, r, k, v in (
            ("ln1g", 1, d, 1.0), ("ln1b", 1, d, 0.0), ("q", d, d, "w1"), ("k", d, d, "w1"), ("v", d, d, "w1"), ("gamma", 1, c.heads, 0.1), ("o", d, d, "w1"),
            ("ln2g", 1, d, 1.0), ("ln2b", 1, d, 0.0), ("f1", d, d * 2, "w1"), ("f1b", 1, d * 2, 0.0), ("f2", d * 2, d, "w1"))]
    return [*out, ("ln3g", 1, d, 1.0), ("ln3b", 1, d, 0.0), ("out", d, 1, "w0.1")]


class Net(nn.Module):
    """Jedna sieť alebo niekoľko sietí rovnakého tvaru, ktoré sa počítajú naraz.

    Grafická karta pri jednej sieti väčšinu času čaká na procesor, ktorý jej po jednom zadáva tisíce malých výpočtov.
    Pri viacerých sieťach je výpočtov rovnako veľa, len sú väčšie. Siete sa navzájom neovplyvňujú.
    [flat] má riadok na sieť a v ňom všetky váhy v poradí súboru modelu."""

    def __init__(self, *configs: Config, flat=None, drum: Drum = FIVE):
        super().__init__()
        c = configs[0]
        if any(o.shape != c.shape for o in configs):
            raise ValueError("Naraz sa dajú počítať len siete rovnakého tvaru.")
        self.configs, self.drum = list(configs), drum
        spec = layout(c, drum)
        self.names = [n for n, *_ in spec]
        self.sizes = [r * k for _, r, k, _ in spec]
        self.shapes = [(r, k) for _, r, k, _ in spec]
        self.blocks = [[(n.split(".")[1], n) for n in self.names if n.startswith(f"{i}.")] for i in range(c.layers if c.kind == "TRANSFORMER" else 0)]
        if flat is None:
            flat = torch.empty(len(configs), sum(self.sizes))
            for row, o in zip(flat, configs):
                # Každá sieť má vlastné semienko, preto nezáleží na tom, s kým sa počíta.
                g = torch.Generator(row.device).manual_seed(o.seed) if row.device.type != "meta" else None
                for part, (_, r, k, start) in zip(row.split(self.sizes), spec):
                    if isinstance(start, float):
                        part.fill_(start)
                    else:
                        limit = float(start[1:]) * math.sqrt(6 / (r + k))
                        part.uniform_(-limit, limit, generator=g)
        self.flat = nn.Parameter(flat)
        # Presnosť násobenia pri učení; výsledok sa vždy overuje v plnej, akú má telefón.
        self.half = torch.float32

        def each(v, *shape):
            return torch.tensor(v, dtype=torch.float32, device=flat.device).view(len(configs), *shape)

        self.register_buffer("on", each([[float(o.inputs >> i & 1) for i in range(FEATURES)] for o in configs], 1, 1, FEATURES), persistent=False)
        self.register_buffer("keep", each([1 - o.dropout for o in configs], 1, 1), persistent=False)

    @property
    def config(self):
        return self.configs[0]

    @config.setter
    def config(self, c):
        self.configs[0] = c

    @property
    def size(self):
        """Počet váh jednej siete."""
        return self.flat.shape[1]

    def marks(self):
        """Jednotka pri váhach, ktoré sa pri učení zmenšujú; posuny a zosilnenia nie."""
        return torch.cat([torch.full((n,), float(r > 1), device=self.flat.device) for n, (r, _) in zip(self.sizes, self.shapes)])

    def pick(self, which):
        """Vybrané siete ako nová skupina."""
        n = Net(*[self.configs[i] for i in which], flat=self.flat.detach()[which].clone(), drum=self.drum)
        n.half = self.half
        return n.train(self.training)

    def drop(self, x):
        if not self.training or all(c.dropout == 0 for c in self.configs):
            return x
        return x * (torch.bernoulli(self.keep.expand_as(x)) / self.keep)

    def gru(self, w, x):
        """[siete, kroky, riadky, vstup] -> posledný stav. Vstupy všetkých krokov sa násobia naraz, slučka má len to, čo musí."""
        i = x.shape[-1]
        zr, bzr = torch.cat([w["gru.wz"], w["gru.wr"]], -1), torch.cat([w["gru.bz"], w["gru.br"]], -1)
        wh = w["gru.wh"]
        # unbind, nie index: ten by pri spätnom prechode zakaždým vyrobil celé pole.
        gates = (x @ zr[:, None, :i] + bzr[:, None]).unbind(1)
        news = (x @ wh[:, None, :i] + w["gru.bh"][:, None]).unbind(1)
        zr, wh = zr[:, i:], wh[:, i:]
        h = x.new_zeros(x.shape[0], x.shape[2], wh.shape[-1])
        for gate, new in zip(gates, news):
            z, r = torch.sigmoid(torch.baddbmm(gate, h, zr)).chunk(2, -1)
            h = torch.lerp(h, torch.tanh(torch.baddbmm(new, r * h, wh)), z)
        return h

    def block(self, w, y, bias):
        c, t = self.config, self.half
        k, n, d = y.shape
        a = norm(y, w["ln1g"], w["ln1b"]).to(t)
        m = torch.cat([w["q"], w["k"], w["v"]], -1).to(t)
        q, key, v = (a @ m).view(-1, self.drum.pool, 3, c.heads, d // c.heads).permute(2, 0, 3, 1, 4).unbind(0)
        mask = (w["gamma"].view(k, 1, -1, 1, 1) * bias).flatten(0, 1).to(t)
        att = F.scaled_dot_product_attention(q, key, v, attn_mask=mask).transpose(1, 2).reshape(k, n, d)
        y = y + self.drop(att @ w["o"].to(t))
        ff = torch.relu(torch.baddbmm(w["f1b"].to(t), norm(y, w["ln2g"], w["ln2b"]).to(t), w["f1"].to(t)))
        return y + self.drop(ff @ w["f2"].to(t))

    def forward(self, data: Data, ts):
        """Skóre [siete, dávka, čísla], nie je to pravdepodobnosť výhry. [ts] má riadok na sieť;
        jeden spoločný rad ťahov dá pri jedinej sieti rovno [dávka, čísla]."""
        k = len(self.configs)
        if ts.dim() == 1:
            s = self(data, ts.expand(k, -1))
            return s[0] if k == 1 else s
        c, b = self.config, ts.shape[1]
        w = {n: p.view(k, *shape) for n, p, shape in zip(self.names, self.flat.split(self.sizes, 1), self.shapes)}
        x = data.x[ts] * self.on
        if c.kind == "MLP":
            h = torch.relu(torch.baddbmm(w["b1"], x.flatten(2), w["w1"]))
            return torch.baddbmm(w["b2"], self.drop(h), w["w2"])
        if c.kind == "GRU":
            h = self.gru(w, data.past(ts, c.seq).transpose(1, 2))
            return torch.baddbmm(w["b"], self.drop(h), w["w"])
        step = torch.stack([data.past(ts, c.seq), data.past(ts, c.seq, near=True)], -1)
        h = self.gru(w, step.transpose(1, 2).flatten(2, 3))
        y = torch.cat([x.flatten(1, 2), h], -1) @ w["embed"] + w["number"].repeat(1, b, 1)
        y = self.drop(y)
        # Pri vypnutom vstupe sú spoločné výskyty nulové.
        bias = (data.pairs[ts] * self.on[..., PAIRS_BIT:PAIRS_BIT + 1])[:, :, None]
        for names in self.blocks:
            y = self.block({short: w[n] for short, n in names}, y, bias)
        return (norm(y, w["ln3g"], w["ln3b"]) @ w["out"]).view(k, b, self.drum.pool)


def norm(x, gain, bias):
    return F.layer_norm(x, x.shape[-1:], eps=1e-5) * gain + bias


def draw_loss(scores, target):
    """Krížová entropia, cieľ je rozdelený rovnako medzi všetky vyžrebované čísla. Náhoda dáva Drum.chance."""
    return -(F.log_softmax(scores.float(), -1) * target).sum(-1) / target.sum(-1)


def write(nets):
    """Každá sieť zo skupiny sa zapíše ako samostatný člen súboru. Verzia 1 patrí 5 z 35, verzia 2 pridáva rozmery osudia."""
    drum = nets[0].drum
    if any(n.drum != drum for n in nets):
        raise ValueError("Siete patria rôznym osudiam.")
    rows = [(c, n, row) for n in nets for c, row in zip(n.configs, n.flat.detach().float().cpu())]
    b = io.BytesIO()
    five = (drum.pool, drum.pick) == (FIVE.pool, FIVE.pick)
    b.write(struct.pack(">ii", MAGIC, 1) if five else struct.pack(">iiiiii", MAGIC, 2, drum.pool, drum.pick, drum.warmup, drum.rounds))
    b.write(struct.pack(">i", len(rows)))
    for c, n, row in rows:
        if not torch.isfinite(row).all():
            raise ValueError("Sieť má poškodené váhy.")
        name = c.encode().encode("ascii")
        b.write(struct.pack(">H", len(name)) + name + struct.pack(">i", len(n.sizes)))
        for part in row.split(n.sizes):
            b.write(struct.pack(">i", len(part)) + part.numpy().astype(">f4").tobytes())
    return b.getvalue()


def read(raw):
    b = io.BytesIO(raw)

    def take(fmt):
        size = struct.calcsize(fmt)
        part = b.read(size)
        if len(part) != size:
            raise ValueError("Súbor modelu je neúplný.")
        return struct.unpack(fmt, part)

    magic, version = take(">ii")
    if magic != MAGIC or version not in (1, 2):
        raise ValueError("Toto nie je súbor modelu.")
    drum = FIVE if version == 1 else Drum(*take(">iiii"))
    count = take(">i")[0]
    if not 1 <= count <= 16:
        raise ValueError("Toto nie je súbor modelu.")
    out = []
    for _ in range(count):
        c = Config.decode(b.read(take(">H")[0]).decode("ascii"))
        sizes = [r * k for _, r, k, _ in layout(c, drum)]
        if take(">i")[0] != len(sizes):
            raise ValueError("Model nesedí s nastavením.")
        parts = []
        for size in sizes:
            if take(">i")[0] != size:
                raise ValueError("Model nesedí s nastavením.")
            a = np.frombuffer(b.read(4 * size), ">f4")
            if a.size != size or not np.isfinite(a).all():
                raise ValueError("Poškodené váhy.")
            parts.append(torch.tensor(a.astype(np.float32)))
        out.append(Net(c, flat=torch.cat(parts)[None], drum=drum))
    return out


def fits_phone(c: Config):
    return c.width <= MAX_WIDTH and c.layers <= MAX_LAYERS and c.seq <= MAX_SEQ


__all__ = ["Config", "Drum", "FIVE", "Data", "Net", "draw_loss", "write", "read", "layout", "fits_phone", "replace", "MAX_PARAMS"]
