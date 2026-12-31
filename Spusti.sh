#!/bin/sh
# Orákulum pre počítač na Linuxe. Nič neinštaluje do systému, všetko je v ~/.orakulum.
cd "$(dirname "$0")" || exit 1
domov="${ORAKULUM_DATA:-$HOME/.orakulum}"
UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="$domov/uv/uv"
if [ ! -x "$UV" ]; then
  echo "  Prvé spustenie: sťahujem uv, ktorý pripraví Python a PyTorch."
  if command -v curl >/dev/null; then stiahni="curl -LsSf"; elif command -v wget >/dev/null; then stiahni="wget -qO-"; else
    echo "  Chýba curl alebo wget. Nainštaluj jeden z nich a spusti program znova."; exit 1
  fi
  $stiahni https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$domov/uv" UV_NO_MODIFY_PATH=1 sh
  [ -x "$UV" ] || { echo "  uv sa nepodarilo stiahnuť. Skontroluj internet a spusti program znova."; exit 1; }
fi
echo "  Prvý raz sa sťahujú rádovo gigabajty podľa karty, potom už štartuje hneď."
export UV_PROJECT_ENVIRONMENT="$domov/prostredie"
exec "$UV" run --no-project --python 3.13 python karta.py "$@"
