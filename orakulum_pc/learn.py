"""Hľadanie siete. Vyberá sa len podľa zastavovacej časti; ťahy arény a testu telefón ani nepošle."""
import math
import random
from dataclasses import replace

import torch
from torch.nn import functional as F

from .net import FIVE, MAX_PARAMS, Config, Data, Drum, Net, draw_loss, fits_phone, layout, read, write

SIZES = {
    # šírky, vrstvy, hlavy
    "svizna": ((48, 64, 96), (1, 2, 3), (2, 4)),
    "velka": ((128, 192, 256), (4, 6, 8), (4, 8)),
    "obrovska": ((384, 512, 768), (8, 12, 16), (8, 16)),
}
# Krátka história: veľká sieť by si ju zapamätala naspamäť, preto menšie rozmery a silnejšia regularizácia, rovnako ako v telefóne.
FEW = {
    "svizna": ((6, 8, 12), (1,), (1, 2)),
    "velka": ((12, 16, 24), (1, 2), (2, 4)),
    "obrovska": ((24, 32, 48), (1, 2, 3), (2, 4)),
}
# Od toľkých ťahov na učenie sa skúšajú siete plnej veľkosti.
PLENTY = 500
# Sieť pre telefón, ktorá sa učí od obrovskej: šírky, vrstvy, hlavy.
STUDENT = ((128, 192), (3, 4), 8)
KEEP = 3
# O koľko musí chyba na overení prevýšiť najlepšiu, aby šlo o učenie naspamäť a nie o šum. Rovnaké číslo má Trainer v telefóne.
GAP = 1e-3
# Koľko sietí sa na grafickej karte učí naraz. Jedna ju nezamestná, väčšinu času by čakala na procesor.
TOGETHER = {"svizna": 16, "velka": 12, "obrovska": 4}


def devices():
    """Karta NVIDIA aj AMD (ROCm) je pre PyTorch „cuda“, Intel „xpu“. Pri viacerých sa berie najsilnejšia samostatná."""
    out = [("cpu", "Procesor")]
    for kind in ("xpu", "cuda"):
        gpu = getattr(torch, kind)
        if gpu.is_available():
            best = max(range(gpu.device_count()), key=lambda i: (strength(gpu.get_device_properties(i)), -i))
            out.insert(0, (f"{kind}:{best}" if best else kind, gpu.get_device_name(best)))
    return out


def strength(p):
    """Grafika v procesore má spoločnú pamäť, preto o nej veľkosť pamäte nič nehovorí."""
    alone = not (getattr(p, "is_integrated", 0) or getattr(p, "is_integrated_gpu", False))
    return alone, getattr(p, "multi_processor_count", 0) or getattr(p, "max_compute_units", 0), p.total_memory


def card(device):
    """Modul karty a jej číslo. Číslo treba vždy: časť funkcií PyTorchu samotné „cuda“ bez čísla odmietne."""
    d = torch.device(device)
    return getattr(torch, d.type), d.index or 0


def precision(device):
    """bfloat16 len tam, kde ho karta naozaj vie. RX 6000 ho len napodobňuje, hoci PyTorch pri AMD vždy tvrdí, že ho vie."""
    kind = torch.device(device).type
    if kind == "cpu":
        return torch.float32
    gpu, i = card(device)
    p = gpu.get_device_properties(i)
    good = p.has_bfloat16_conversions if kind == "xpu" else not (torch.version.hip and p.gcnArchName.startswith("gfx10"))
    return torch.bfloat16 if good else torch.float32


def free(device):
    """Voľná pamäť karty vrátane tej, ktorú si program už drží."""
    gpu, i = card(device)
    held = gpu.memory_reserved(i)
    try:
        return gpu.mem_get_info(i)[0] + held
    except RuntimeError:
        # Niektoré ovládače Intel voľnú pamäť nepovedia.
        return gpu.get_device_properties(i).total_memory * 0.7


def full(e):
    """Plná pamäť. Ovládače AMD a Intel ju občas ohlásia len obyčajnou chybou s textom."""
    return isinstance(e, torch.OutOfMemoryError) or any(s in str(e).lower() for s in ("out of memory", "out_of_device_memory", "out_of_host_memory", "out_of_resources"))


def candidate(size, seed, turn, like=None, few=False):
    """Nastavenie siete číslo [turn]. S [like] má jej tvar, aby sa s ňou dala učiť naraz. [few] je hra s krátkou históriou."""
    r = random.Random(seed * 1_000_003 + turn)
    widths, layers, heads = (FEW if few else SIZES)[size]
    inputs = 63 & ~(1 << r.randrange(6)) if r.randrange(3) == 0 else 63
    seqs, drops, speeds, decays = ((3, 6, 10), (0.3, 0.4, 0.5), (5e-4, 1e-3, 2e-3), (0.15, 0.3, 0.5)) if few else ((12, 20, 40), (0.1, 0.2, 0.35, 0.5), (1e-4, 3e-4, 6e-4, 1e-3), (0.02, 0.05, 0.15, 0.4))
    c = Config("TRANSFORMER", r.choice(widths), r.choice(heads), r.choice(seqs), r.choice(drops), r.choice(speeds), r.choice(decays), inputs, r.randrange(1_000_000), r.choice(layers))
    return replace(c, width=like.width, heads=like.heads, seq=like.seq, layers=like.layers) if like else c


def room(c, device, drum=FIVE):
    """Koľko sietí tvaru [c] sa pohodlne zmestí do voľnej pamäte karty.
    Radšej menej: Windows pri plnej karte chybu nehlási, len začne používať pomalú pamäť počítača."""
    if device == "cpu":
        return 1
    # Váhy, gradient, dva priemery optimalizátora, najlepšia epocha a medzivýsledky na jeden krok; odmerané na všetkých troch veľkostiach.
    wide = 1 if precision(device) == torch.bfloat16 else 2
    one = 22 * sum(r * k for _, r, k, _ in layout(c, drum)) + 32 * drum.pool * (23 * c.seq * c.hidden + 48 * wide * c.layers * c.width)
    return max(1, int(free(device) * 0.8 / one))


def losses(net, data, ts):
    """Chyba každej siete zo skupiny, počítaná v plnej presnosti ako v telefóne."""
    net.eval()
    half, net.half = net.half, torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        out = torch.cat([draw_loss(net(data, row), data.target(row)) for row in ts.expand(len(net.configs), -1).split(256, 1)], 1).mean(1).tolist()
    net.half = half
    return out


def answers(net, data, ts):
    """Rozdelenie, ktoré sieť dáva číslam pred každým ťahom z [ts]: [siete, ťahy, čísla]. Ostatné ťahy ostanú nulové."""
    net.eval()
    net.half = torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    out = torch.zeros(len(net.configs), data.size + 1, net.drum.pool, device=ts.device)
    with torch.no_grad():
        for t in ts.split(256):
            out[:, t] = net(data, t.expand(len(net.configs), -1)).softmax(-1)
    return out


class Steps:
    """To isté ako orezanie gradientu a torch.optim.AdamW, ale každá sieť zo skupiny má vlastnú rýchlosť učenia a vlastné orezanie."""

    def __init__(self, net, scale=1.0):
        def column(v):
            return torch.tensor(v, dtype=torch.float32, device=net.flat.device)[:, None]

        self.net, self.n, self.marks = net, 0, net.marks()
        self.lr, self.decay = column([c.lr * scale for c in net.configs]), column([c.decay for c in net.configs])
        self.m, self.v = torch.zeros_like(net.flat.detach()), torch.zeros_like(net.flat.detach())

    @torch.no_grad()
    def step(self):
        p, g = self.net.flat, self.net.flat.grad
        self.n += 1
        lr = self.lr * min(1.0, self.n / 40)
        g.mul_((1 / (g.norm(dim=1, keepdim=True) + 1e-6)).clamp(max=1))
        self.m.lerp_(g, 0.1)
        self.v.mul_(0.999).addcmul_(g, g, value=0.001)
        p.sub_((p * self.marks).mul_(lr * self.decay))
        size = self.v.sqrt().div_(math.sqrt(1 - 0.999 ** self.n)).add_(1e-8)
        p.sub_((self.m / size).mul_(lr / (1 - 0.9 ** self.n)))
        self.net.flat.grad = None

    def pick(self, rows):
        """Ďalej sa učia už len vybrané siete."""
        self.net = self.net.pick(rows)
        self.lr, self.decay, self.m, self.v = (t[rows] for t in (self.lr, self.decay, self.m, self.v))


def train(net, data, first, stop, epochs, patience, scale=1.0, teacher=None, known=False, go=lambda: True, on=lambda *a: None):
    """Naučí celú skupinu naraz a vráti najlepšiu chybu každej siete. Každá má vlastné poradie ťahov aj vlastné včasné zastavenie.
    S [teacher], čo je výsledok answers(), sa učia napodobniť jeho odpovede.

    Keď [go] povie dosť, platí najlepšia hotová epocha. Bez jedinej hotovej epochy je chyba nekonečno: nenaučená sieť
    má chybu blízko náhody a pri výbere by občas porazila naučené. [known] je sieť, ktorá sa už učila, tej stačí aj kúsok;
    jej chyba pred učením je nultá epocha, takže sa nikdy nevráti horšia, než prišla.

    Proti učeniu naspamäť: každá sieť skončí, keď sa [patience] epoch nezlepší, alebo keď jej tri epochy po sebe chyba
    na učení klesá a na overení rastie citeľne nad najlepšiu. Vždy platia váhy z najlepšej epochy."""
    k = len(net.configs)
    cuda = data.x.device.type == "cuda"
    net.half = precision(data.x.device)
    mixes = [torch.Generator().manual_seed(c.seed) for c in net.configs]
    torch.manual_seed(net.config.seed)
    opt = Steps(net, scale)
    best, best_flat, bad, curves = [math.inf] * k, net.flat.detach().clone(), [0] * k, [[] for _ in range(k)]
    rows = list(range(k))  # siete, ktoré sa ešte učia
    if known:
        best = [loss if math.isfinite(loss) else math.inf for loss in losses(net, data, stop)]
    alive = True
    for epoch in range(epochs):
        opt.net.train()
        torch.backends.cuda.matmul.allow_tf32 = cuda
        total = torch.zeros(len(rows), device=first.device)
        order = first[torch.stack([torch.randperm(len(first), generator=mixes[i]) for i in rows]).to(first.device)]
        which = torch.tensor(rows, device=first.device)[:, None]
        for ts in order.split(32, 1):
            if not go():
                alive = False
                break
            guess = F.log_softmax(opt.net(data, ts).float(), -1)
            loss = -(guess * data.target(ts)).sum(-1).mean(1) / data.drum.pick
            total += loss.detach() * ts.shape[1]
            if teacher is not None:
                loss = 0.2 * loss - (guess * teacher[which, ts]).sum(-1).mean(1)
            # Súčet cez siete: gradient každej závisí len od jej vlastnej chyby.
            loss.sum().backward()
            opt.step()
        if not alive and (epoch or not known):
            break
        seen = losses(opt.net, data, stop)
        learned = (total / len(first)).tolist()
        stay = []
        for at, i in enumerate(rows):
            if not math.isfinite(seen[at]):
                continue
            curves[i].append((learned[at], seen[at]))
            if seen[at] < best[i] - 1e-6:
                best[i], bad[i] = seen[at], 0
                best_flat[i] = opt.net.flat.detach()[at]
            else:
                bad[i] += 1
            c = curves[i]
            apart = bad[i] >= 3 and len(c) >= 4 and c[-1][1] > best[i] * (1 + GAP) and all(c[j][0] < c[j - 1][0] and c[j][1] > c[j - 1][1] for j in (-3, -2, -1))
            if bad[i] < patience and not apart:
                stay.append(at)
        shown = min(range(k), key=lambda i: best[i])
        if curves[shown]:
            on(curves[shown])
        if not alive or not stay:
            break
        if len(stay) < len(rows):
            opt.pick(stay)
            rows = [rows[at] for at in stay]
    net.flat = torch.nn.Parameter(best_flat)
    return best


def joint(nets, data, ts):
    """Chyba súboru sietí: ich skóre sa po vycentrovaní spriemerujú, rovnako ako v telefóne."""
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        total = 0
        for n in nets:
            s = torch.cat([n.eval()(data, t) for t in ts.split(256)])
            total = total + s - s.mean(-1, keepdim=True)
        return draw_loss(total / len(nets), data.target(ts)).mean().item()


class Search:
    """Skúša siete, kým má čas. Stav po každej hotovej skupine uloží [save], takže sa dá pokračovať."""

    def __init__(self, job, start, device, kept=None, tried=0, save=lambda *a: None, on=lambda **a: None, go=lambda: True, more=None):
        self.job, self.device, self.save, self.on, self.go = job, device, save, on, go
        drum = Drum(*job["osudie"]) if job.get("osudie") else FIVE
        self.data = Data(job["tahy"], device, drum, job.get("od"))
        a, b, c, d = job["casti"]
        self.first, self.stop = torch.arange(a, b, device=device), torch.arange(c, d, device=device)
        self.few = b - a < PLENTY
        self.start = read(start)
        self.kept = kept or []  # (chyba, bajty)
        self.tried = tried
        self.most = TOGETHER[job["velkost"]]
        if device != "cpu":
            # Bez hranice by ovládač vo Windows namiesto chyby potichu použil pomalú pamäť počítača.
            gpu, i = card(device)
            gpu.set_per_process_memory_fraction(0.85, i)
        on(sampion=joint([n.to(device) for n in self.start], self.data, self.stop))
        if more:
            # Sieť tej istej hry z knižnice (import alebo minulá práca) je ďalší štart; šampiónom telefónu nie je.
            self.start += [n.to(device) for n in read(more) if n.drum == self.data.drum and fits_phone(n.config)]

    def group(self):
        """Nastavenia sietí, ktoré sú na rade a budú sa učiť naraz."""
        size, seed = self.job["velkost"], self.job["seed"]
        c = candidate(size, seed, self.tried, few=self.few)
        return [c, *(candidate(size, seed, self.tried + i, c, self.few) for i in range(1, min(self.most, room(c, self.device, self.data.drum))))]

    def one(self):
        """Naučí ďalšiu skupinu. Vráti chybu každej siete a skupinu, z ktorej sa dajú zapísať."""
        curve = dict(go=self.go, on=lambda k: self.on(krivka=k))
        if self.tried < len(self.start):
            # Najprv sa skúsi zlepšiť to, čo telefón už má.
            net = self.start[self.tried].pick([0])
            net.config = replace(net.config, seed=net.config.seed + self.job["seed"] % 1000 + 1)
            self.on(uloha="Dotrénúvam sieť z telefónu", siet=net.config.describe(), parametre=net.size, krivka=[])
            return train(net, self.data, self.first, self.stop, 20, 5, 0.2, known=True, **curve), net
        cs = self.group()
        net = Net(*cs, drum=self.data.drum).to(self.device)
        names = f"{self.tried + 1}. sieť" if len(cs) == 1 else f"{self.tried + 1}. až {self.tried + len(cs)}. sieť naraz"
        self.on(uloha=names, siet=cs[0].describe(), parametre=net.size, krivka=[])
        # Epocha krátkej histórie má len pár krokov, preto ich treba viac.
        best = train(net, self.data, self.first, self.stop, *((200, 25) if self.few else (60, 8)), **curve)
        good = [i for i, loss in enumerate(best) if math.isfinite(loss)]
        if fits_phone(cs[0]) or not good:
            return best, net
        # Obrovská sieť sa do telefónu nezmestí, menšia sa od nej naučí jej odpovede.
        # Učiteľ sa už nemení, preto stačí jeho odpovede vypočítať raz a pamäť po ňom uvoľniť.
        teacher = answers(net.pick(good), self.data, self.first)
        del net
        r = random.Random(cs[0].seed)
        widths, layers, heads = STUDENT
        shape = dict(width=r.choice(widths), heads=heads, layers=r.choice(layers), dropout=0.1, lr=6e-4)
        student = Net(*(replace(cs[i], **shape) for i in good), drum=self.data.drum).to(self.device)
        self.on(uloha="Prenášam znalosti do siete pre telefón" if len(good) == 1 else "Prenášam znalosti do sietí pre telefón", siet=student.config.describe(), parametre=student.size, krivka=[])
        learned = train(student, self.data, self.first, self.stop, 60, 8, teacher=teacher, **curve)
        return learned + [math.inf] * (len(cs) - len(good)), student

    def run(self, left):
        """[left]() vracia zostávajúce sekundy. Vráti (chyba, bajty) najlepšej siete alebo súboru sietí."""
        while self.go() and left() > 0:
            try:
                best, net = self.one()
            except RuntimeError as e:
                if not full(e):
                    raise
                best = None
            if best is None:
                # Až tu, lebo kým sa výnimka spracúva, drží v pamäti karty celú sieť.
                if self.device != "cpu":
                    card(self.device)[0].empty_cache()
                if self.most > 1:
                    self.most //= 2
                    continue
                self.tried += 1
                self.on(sprava="Táto sieť sa do pamäte karty nezmestila, skúšam inú.")
                continue
            good = [i for i, loss in enumerate(best) if math.isfinite(loss)]
            if not good and not self.go():
                break  # Nestihla ani jednu epochu, po reštarte príde na rad znova.
            self.tried += len(best)
            self.kept = sorted(self.kept + [(best[i], write([net.pick([i])])) for i in good], key=lambda k: k[0])[:KEEP]
            del net
            self.save(self.kept, self.tried)
            self.on(vyskusane=self.tried, najlepsia=self.kept[0][0] if self.kept else None)
        if not self.kept:
            return None
        return self.best()

    def best(self):
        """Najlepšia jedna, alebo priemer najlepších, ak je na zastavovacej časti lepší."""
        nets = [read(raw)[0].to(self.device) for _, raw in self.kept]
        together = joint(nets, self.data, self.stop)
        return (together, write(nets)) if len(nets) > 1 and sum(n.size for n in nets) <= MAX_PARAMS and together < self.kept[0][0] else self.kept[0]
