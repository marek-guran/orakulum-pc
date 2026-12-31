import argparse
import os
import sys
import threading
import webbrowser

from . import link
from .desk import Desk
from .page import Page


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(prog="orakulum_pc", description="Tréning siete pre appku Orákulum")
    a.add_argument("--port", type=int, default=link.PORT)
    a.add_argument("--bez-okna", action="store_true", help="neotvárať prehliadač")
    q = a.parse_args()
    try:
        desk = Desk()
        server = link.Server(desk, q.port)
        page = Page(desk, q.port + 1)
    except OSError as e:
        sys.exit(f"Port {q.port} je obsadený. Program už asi beží v inom okne. ({e})")
    stop = threading.Event()
    threading.Thread(target=link.beacon, args=(desk, q.port, stop), daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=page.serve_forever, daemon=True).start()
    print(f"\n  Orákulum pre počítač\n\n  Učí sa na: {desk.label()}\n  Adresa:    {', '.join(link.addresses()) or 'bez siete'}\n  Okno:      {page.url}\n\n  Toto okno nechaj otvorené. Ukončíš ho klávesmi Ctrl+C.\n", flush=True)
    if desk.warning:
        print(f"  Pozor: {desk.warning}\n", flush=True)
    # Na Linuxe bez plochy by sa otvoril textový prehliadač priamo v tomto okne.
    if not q.bez_okna and (not sys.platform.startswith("linux") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        webbrowser.open(page.url)
    try:
        while True:
            stop.wait(3600)
    except KeyboardInterrupt:
        print("  Ukladám a končím.")
    stop.set()
    desk.close()
    server.shutdown()


if __name__ == "__main__":
    main()
