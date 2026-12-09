#!/bin/bash
# Cadena del fragmento piridínico: fuerzas en la geometría de tbkit (GPAW), relajación con
# tbkit y con GPAW, e informe. Cada paso se salta si ya dejó su archivo.
set -e
cd /home/user/Cc/packages/tbkit
P=/home/user/Cc/.venv/bin/python
F=out/helix480/piridinico_fragmento/fragmento.py
# Fuerzas PBE sin relajar (comparar con L3 en la hélice entera).
$P $F punto gpaw
# Relajación con tbkit (minutos) y con PBE (horas).
$P $F relajar tb
$P $F relajar gpaw
# Distancias de la divacancia.
$P $F informe
