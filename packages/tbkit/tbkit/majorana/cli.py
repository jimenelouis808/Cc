"""``tbkit-majorana``: abre la ventana, o ejecuta un caso sin ella.

    tbkit-majorana                          ventana
    tbkit-majorana caso.json                ventana con ese caso
    tbkit-majorana caso.json --sin-ventana -o resultado.json
    tbkit-majorana --plantilla caso.json    escribe un caso de partida para editarlo
"""

from __future__ import annotations

import argparse
import sys

from . import tasks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tbkit-majorana", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("caso", nargs="?", help="JSON con el caso")
    p.add_argument("--sin-ventana", action="store_true", help="calcula y termina")
    p.add_argument("--sin-mapa", action="store_true", help="con --sin-ventana, salta el mapa")
    p.add_argument("--plantilla", metavar="JSON", help="escribe el caso de partida y termina")
    p.add_argument("-o", "--salida", default="resultado_majorana.json", help="JSON de resultados")
    a = p.parse_args(argv)
    if a.plantilla:
        print(f"Escrito {tasks.guarda(a.plantilla, tasks.completa())}")
        return 0
    try:
        caso = tasks.abre(a.caso) if a.caso else tasks.completa()
        if a.sin_ventana:
            print(f"Escrito {tasks.guarda(a.salida, caso, tasks.ejecuta(caso, not a.sin_mapa))}")
            return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    try:
        from .app import abre_ventana
    except ImportError as error:
        raise SystemExit("La ventana necesita PySide6 y matplotlib: uv sync --all-packages "
                         f"--extra dev --extra gui ({error})") from error
    return abre_ventana(caso)


if __name__ == "__main__":
    sys.exit(main())
