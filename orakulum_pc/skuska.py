"""Skúška karty: rovnaké učenie na karte aj na procesore musí dať takmer rovnaký výsledok. Beží v samostatnom procese."""
import math
import random
import subprocess
import sys
from pathlib import Path

import torch

from . import learn
from .net import Config, Data, Net, write


def needed(device):
    """Karty NVIDIA sú overené, skúša sa len AMD a Intel."""
    return torch.device(device).type == "xpu" or bool(torch.version.hip)


def build():
    return torch.__version__


def check(device, limit=600):
    """Prázdny text, keď je karta v poriadku, inak dôvod."""
    try:
        r = subprocess.run([sys.executable, "-m", "orakulum_pc.skuska", device], cwd=Path(__file__).parents[1], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
    except subprocess.TimeoutExpired:
        return "Karta počas skúšky neodpovedala."
    return "" if r.returncode == 0 else (r.stderr.strip().splitlines() or [f"Skúška spadla, kód {r.returncode}."])[-1]


def curves(device):
    r = random.Random(5)
    masks = [sum(1 << n for n in r.sample(range(35), 5)) for _ in range(460)]
    data = Data(masks, device)
    out = []
    net = Net(*(Config("TRANSFORMER", 32, 4, 6, dropout=0.0, lr=lr, seed=i, layers=2) for i, lr in enumerate((5e-4, 1e-3)))).to(device)
    best = learn.train(net, data, torch.arange(50, 400, device=device), torch.arange(400, 460, device=device), 3, 3, on=lambda k: out.append(k[-1][1]))
    learn.answers(net, data, torch.arange(50, 90, device=device))
    return best + out


def main(device):
    here, there = curves("cpu"), curves(device)
    if len(here) != len(there) or any(not math.isfinite(b) or abs(a - b) > 0.02 for a, b in zip(here, there)):
        sys.exit(f"Karta počíta inak ako procesor: {there} namiesto {here}.")
    # Príprava práce presne ako pri učení: hranica pamäte a veľkosť skupiny.
    r = random.Random(6)
    job = {"tahy": [sum(1 << n for n in r.sample(range(35), 5)) for _ in range(460)], "casti": [50, 400, 400, 460], "velkost": "svizna", "seed": 1}
    learn.Search(job, write([Net(Config(width=8))]), device).group()


if __name__ == "__main__":
    main(sys.argv[1])
