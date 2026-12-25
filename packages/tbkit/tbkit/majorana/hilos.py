"""Un solo hilo de álgebra lineal para los cálculos de muchas matrices pequeñas."""

from __future__ import annotations

from functools import wraps


def un_hilo(funcion):
    """Ejecuta ``funcion`` con un hilo de BLAS: con matrices pequeñas, repartirlas entre
    núcleos tarda más que hacerlas."""
    @wraps(funcion)
    def limitada(*args, **kwargs):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:                       # solo se pierde velocidad
            return funcion(*args, **kwargs)
        with threadpool_limits(limits=1):
            return funcion(*args, **kwargs)
    return limitada
