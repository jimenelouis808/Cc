# Contacto carbono-NbSe2: el acoplamiento real

Es el dato que más puede descartar la idea (`../../LIMITES.md`): el par aguanta con 10 a 30 meV y se usa 20, que es de
grafeno.

| Celda | Átomos | Para qué |
|---|---|---|
| `grafeno`, 5×5 sobre √13×√13 | 89 | Calibrar el método contra los 20 meV publicados |
| `janus`, dos periodos sobre NbSe2, a 23.4° | 155 | Salto, imán y carga de la cinta en contacto |

```bash
GPAW=~/gpaw-env/bin NP=4 nohup bash correr_todas.sh > todas.log 2>&1 &    # en la Legion
uv run python majorana_zgnr/dft/contacto/analiza.py                        # al terminar
```

Los resultados son `salida/*.json` (pequeños). `git add -f` los sube; los `.gpw`, no.

**Método del salto.** `fragmentos.py` usa los estados del NbSe2 aislado, en un solo proceso y momento a momento. Partir
en dos la base de la celda conjunta no vale: los orbitales del Nb imitan los del carbono y aparecen estados falsos del
metal. En el grafeno era una copia del punto de Dirac a +0.28 eV, que no está en ninguno de los 13 momentos del NbSe2
solo (`nbse2_solo.py`). El campo `salto` de `resultados/contacto/grafeno_3.50.json` es de ese método y no debe usarse.

**Calibración.** El único estado del metal cercano al nivel de Fermi está a −0.21 eV (modelo, −0.23). A 3.57 Å, la
distancia publicada, t sale entre 22 y 25 meV según la forma del salto, frente a ~20.

**Memoria.** La Janus llega a unos 12 GB con 2 procesos (`NP=2`, 2 hilos). Con 4 se pasa de 16 GB.

**Límites.** Sin espín-órbita. El NbSe2 va comprimido un 1.0 % (grafeno) y un 1.7 % (cinta). Átomos sin relajar: se
mueve el carbono en bloque a tres alturas. Los orbitales `dzp` se cortan a cierta distancia y pueden quedarse cortos en el
salto; la calibración con grafeno lo mide. La cinta va a 23.4°, no al giro del dispositivo.

**Validación y metal corregido.** `valida_gani.py` (curva publicada del gap frente al giro), `nbse2_bandas.py` (bandas del
NbSe2, unos 2 min), `ajusta_nbse2.py` (reajuste del modelo) y `frontera_con_contacto.py` (cinta finita con dos tramos).

**Dispositivo.** `barrido_puerta.py` (una puerta), `fase_con_giro.py` y `codo.py` (sin puerta), `figura_barrido.py`, `figura_giro.py` y
`gamma_real.py` (del recorrido libre a Γ). `METAL=NbSe2-DFT` hace que `acoplamiento_cinta.py` calibre con el metal corregido.
