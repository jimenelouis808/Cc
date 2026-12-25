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

**Límites.** Sin espín-órbita. El NbSe2 va comprimido un 1.0 % (grafeno) y un 1.7 % (cinta). Átomos sin relajar: se
mueve el carbono en bloque a tres alturas. Los orbitales `dzp` se cortan a cierta distancia y pueden quedarse cortos en el
salto; la calibración con grafeno lo mide. La cinta va a 23.4°, no al giro del dispositivo.
