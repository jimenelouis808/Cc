#!/bin/bash
# Cadena de GPAW del fragmento de la amina: fuerzas en la geometría de tbkit, relajación del
# centro, modos del centro e informe. Cada paso se salta si ya dejó su archivo.
set -e
cd /home/user/Cc/packages/tbkit
P=/home/user/Cc/.venv/bin/python
F=out/helix480/amina_fragmento/fragmento.py
# Fuerzas PBE sin relajar (comparar con las de L3 en la hélice entera).
$P $F punto gpaw
# Relajación del centro con PBE.
$P $F relajar gpaw
# Hessiana del centro por diferencias finitas.
$P $F modos gpaw
# Comparación con tbkit.
$P $F informe
