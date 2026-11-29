# Flujo de trabajo en la Legion (Ubuntu)

Cómo tener el workspace en la Legion, correr ahí lo que no corre en la nube (GPAW) y
devolver los resultados para revisarlos juntos, sin bajar cada vez el zip completo.

## 1. Una sola vez

```bash
sudo apt install git openmpi-bin
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv
sudo apt install gh && gh auth login                   # para poder hacer push (o una clave SSH)
```

**Clonar sin lo pesado.** Un clon parcial (`--filter=blob:none`) sólo baja los archivos que
se van a usar, y el *sparse checkout* deja fuera las escenas de modelos_SEM (~310 MB) y los
paneles 4K del catálogo (~120 MB). Medido: ~156 MB en disco contra ~600 MB del árbol completo.

```bash
git clone --filter=blob:none --no-checkout https://github.com/jimenelouis808/Cc.git
cd Cc
git sparse-checkout set --no-cone '/*' \
    '!/packages/nanocarbon_lab/modelos_SEM/' \
    '!/catalogo/panels_es/' '!/catalogo/panels_en/' \
    '!/catalogo/catalogo.png' '!/catalogo/catalogue.png'
git checkout main
uv sync --all-packages --extra dev
```

Si algún día hace falta una carpeta excluida: `git sparse-checkout add /catalogo/panels_es/`
(la baja en ese momento). Para volver a todo: `git sparse-checkout disable`.

**GPAW.** El conductor `run_dft.py` sólo necesita ASE, numpy, GPAW y, para las carpetas de
H₂, `dftd3`. Si ya tienes GPAW en un entorno propio, úsalo tal cual:

```bash
~/gpaw-env/bin/pip install dftd3                       # junto a tu GPAW
```

(Instalarlo dentro del entorno de uv también sirve, `uv pip install gpaw dftd3`, pero
`uv sync` lo quita, porque no está en el lockfile; hay que repetirlo después de cada sync.)

## 2. Cada vez que empiezas

```bash
cd Cc
git pull                     # baja sólo lo que cambió (no el zip entero)
uv sync --all-packages       # pone las dependencias al día
```

## 3. Correr los cálculos DFT

```bash
cd packages/tbkit/estudios/dft_portatil
NP=4 GPAW_PYTHON=~/gpaw-env/bin/python nohup bash correr_todas.sh > todas.log 2>&1 &
tail -f todas.log
```

Va carpeta por carpeta (primero las de H₂, que son pequeñas), salta las terminadas, y si se
corta se relanza con el mismo comando. Para ver una carpeta: `uv run carbonforge dft estado
bandas_tagami_8-4-2-p`. Al final corre el análisis solo.

## 4. Gráficas y tabla

```bash
cd packages/tbkit
uv run python estudios/dft_portatil_analizar.py estudios/dft_portatil
```

Escribe `estudios/dft_portatil/analisis/`: `resumen.md` (todas las cifras, comparadas con
tbkit π y Xu y con la literatura), `resumen.json`, y las figuras `bandas_brechas.png`,
`bandas_niveles.png`, `h2_enlace.png`, `boro_sitios.png`. Funciona con resultados parciales:
lo que falta sale como pendiente.

## 5. Devolverme los resultados

Lo que dejan los cálculos (`tareas/*.json`, los `.txt` de GPAW, `relax.traj`,
`resultado.json` y `analisis/`) es pequeño y está pensado para ir al repositorio; lo pesado
de cada motor está en `.gitignore`.

```bash
cd ~/Cc
git add packages/tbkit/estudios/dft_portatil
git commit -m "Resultados DFT de la Legion: <qué terminó>"
git pull --rebase && git push
```

y en el chat: «subí resultados». Yo hago `git pull`, leo `analisis/resumen.md` y los
`resultado.json`, y seguimos desde ahí.

Sin git (o con prisa): comprime la carpeta y súbela al chat.

```bash
cd ~/Cc/packages/tbkit/estudios
zip -r resultados_dft.zip dft_portatil -x '*/tareas/qe_*/*' '*.gpw'
```

## Lo que no hay que hacer

- Bajar el zip de GitHub para actualizar: son cientos de MB cada vez; `git pull` son KB.
- Cambiar una `solicitud.json` que ya empezó: el conductor se niega a seguir. Se pide otra
  carpeta.
- Subir archivos `.gpw` o carpetas `qe_*`: son reiniciables y pesan GB.
