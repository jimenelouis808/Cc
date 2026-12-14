#!/usr/bin/env bash
# Descarga el juego 3ob-3-1 (DFTB3, Elstner et al.) en iones_tb/skf_3ob, fuera de git: su
# licencia (CC BY-SA 4.0, citar las referencias del README) no permite empaquetarlo con tbkit.
# Citar: Gaus, Goez, Elstner, JCTC 9, 338 (2013); Kubillus et al., JCTC 11, 332 (2015).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/skf_3ob/C-C.skf" ] && { echo "3ob ya está en $HERE/skf_3ob"; exit 0; }
TMP="$(mktemp -d)"
git clone -q --depth 1 https://github.com/dftbparams/3ob.git "$TMP/3ob"
mkdir -p "$HERE/skf_3ob"
cp "$TMP"/3ob/skfiles/*.skf "$TMP/3ob/README" "$TMP/3ob/LICENSE" "$HERE/skf_3ob/"
rm -rf "$TMP"
echo "3ob en $HERE/skf_3ob"
