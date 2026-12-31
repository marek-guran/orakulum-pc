"""Zistí grafickú kartu, pripraví pre ňu PyTorch a spustí program. Beží ešte pred inštaláciou, preto len so štandardnou knižnicou."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "nvidia": "NVIDIA (CUDA)",
    "amd-rx9000": "AMD Radeon RX 9000 (ROCm)",
    "amd-rx7000": "AMD Radeon RX 7000 (ROCm)",
    "amd-ryzenai": "AMD Ryzen AI (ROCm)",
    "amd-rx6000": "AMD Radeon RX 6000 (ROCm)",
    "intel": "Intel Arc (XPU)",
    "cpu": "procesor",
}
# Druhá číslica gfx verzie nestačí: 11.0 je RX 7000, 11.5 Ryzen AI.
GFX = {(10, 3): "amd-rx6000", (11, 0): "amd-rx7000", (11, 5): "amd-ryzenai", (12, 0): "amd-rx9000"}
# Vo Windows gfx verziu bez ovládača ROCm nevidno, preto sa číta z mena. Poradie je dôležité: 7900 a 780M sú iné rady.
NAMES = (
    (r"RX\s*90\d\d|R9[67]\d\d", "amd-rx9000"),
    (r"RX\s*7\d{3}|W7\d{3}|V710|\b7[468]0M\b", "amd-rx7000"),
    (r"\b8[4-9]0M\b|\b80[4-6]0S\b", "amd-ryzenai"),
    (r"RX\s*6\d{3}|W6\d{3}|\b6[1-8]0M\b", "amd-rx6000"),
)
# Prvé dve číslice označenia: Arc A, Arc B, Core Ultra 1 a 2, Lunar Lake, Panther Lake. Staršie Intel UHD a Iris PyTorch nepozná.
ARC = ("56", "e2", "7d", "64", "b0", "fd")


def amd(name):
    return next((v for pattern, v in NAMES if re.search(pattern, name, re.I)), None)


def choose(cards, gfx=()):
    """[cards] sú (výrobca, označenie, meno), [gfx] verzie z ovládača AMD na Linuxe."""
    found = set()
    for vendor, device, name in cards:
        if vendor == "10de":
            found.add("nvidia")
        elif vendor == "1002" and (v := amd(name)):
            found.add(v)
        elif vendor == "8086" and device[:2] in ARC:
            found.add("intel")
    found |= {GFX[g] for g in gfx if g in GFX}
    # Samostatná karta má prednosť pred tou v procesore: Ryzen má slabú grafiku RX 6000 aj vedľa Arcu.
    order = ("nvidia", "amd-rx9000", "amd-rx7000", "intel", "amd-ryzenai", "amd-rx6000")
    return next((v for v in order if v in found), "cpu")


def windows():
    ask = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; ConvertTo-Json @(Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID)"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, timeout=60).stdout.decode("utf-8", "replace")
    return parse(out), ()


def parse(out):
    cards, found = [], json.loads(out or "[]")
    # Starší PowerShell vie zoznam zabaliť do objektu alebo jedinú kartu vrátiť bez zoznamu.
    if isinstance(found, dict):
        found = found.get("value", [found])
    for c in found:
        m = re.match(r"PCI\\VEN_(\w{4})&DEV_(\w{4})", c.get("PNPDeviceID") or "", re.I)
        if m:
            cards.append((m[1].lower(), m[2].lower(), c.get("Name") or ""))
    return cards


def linux(root="/"):
    def text(p):
        try:
            return p.read_text().strip()
        except OSError:
            return ""

    cards, gfx = [], []
    for d in Path(root, "sys/bus/pci/devices").glob("*"):
        if text(d / "class").startswith("0x03"):
            cards.append((text(d / "vendor")[2:], text(d / "device")[2:], ""))
    for p in Path(root, "sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        m = re.search(r"^gfx_target_version (\d+)", text(p), re.M)
        if m and int(m[1]):
            v = int(m[1])
            gfx.append((v // 10000, v // 100 % 100))
    # Vo WSL kartu v zozname PCI nevidno, ovládač NVIDIA tam má svoj program.
    if Path(root, "usr/lib/wsl/lib/nvidia-smi").exists():
        cards.append(("10de", "", ""))
    return cards, gfx


def detect():
    try:
        variant = choose(*(windows() if os.name == "nt" else linux()))
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"  Kartu sa nepodarilo zistiť ({e}).")
        return "cpu"
    return variant if platform.machine().lower() in ("amd64", "x86_64") or variant == "nvidia" else "cpu"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.platform.startswith("linux"):
        libc, version = platform.libc_ver()
        if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 28):
            sys.exit("  PyTorch potrebuje systém s glibc 2.28 alebo novším. Alpine a iné systémy s musl nepodporuje.")
    want = os.environ.get("ORAKULUM_KARTA", "").strip().lower()
    if want and want not in VARIANTS:
        sys.exit(f"  ORAKULUM_KARTA môže byť: {', '.join(VARIANTS)}")
    variant = want or detect()
    print(f"  Pripravujem program pre: {VARIANTS[variant]}", flush=True)
    uv = os.environ.get("UV") or shutil.which("uv")
    here = Path(__file__).resolve().parent

    def sync(v):
        return subprocess.run([uv, "sync", "--frozen", "--no-dev", "--extra", v], cwd=here).returncode == 0

    try:
        if not sync(variant):
            if variant == "cpu" or not sync("cpu"):
                sys.exit("  Balíky sa nepodarilo stiahnuť. Skontroluj internet a miesto na disku a spusti program znova.")
            print("  Balíky pre kartu sa nepodarilo pripraviť, tentoraz sa učí na procesore.")
            variant = "cpu"
        env = {**os.environ, "ORAKULUM_KARTA": variant}
        sys.exit(subprocess.run([uv, "run", "--no-sync", "python", "-m", "orakulum_pc", *sys.argv[1:]], cwd=here, env=env).returncode)
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
