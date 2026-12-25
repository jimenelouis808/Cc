"""Todos los textos de ayuda de la ventana, juntos para poder corregirlos sin tocar código."""

#: Guía de cada página: qué se hace, cómo se lee y qué no dice.
PAGINAS = {
    "Inicio": ("Buscamos un cable de carbono magnético que, puesto sobre un superconductor Ising, "
               "atrape Majoranas: estados a energía cero que valen como media partícula. Sigue las "
               "páginas de izquierda a derecha.", "", ""),
    "1 · Cinta": (
        "Construye la cinta y calcula su magnetismo (modelo π con Hubbard de campo medio).",
        "Las bandas de cada espín van en un color. Busca una zona donde el nivel de Fermi corte "
        "una sola banda de un solo espín: es el cable de un canal que hace falta.",
        "El modelo solo ve los electrones π. El magnetismo de campo medio no tiene fluctuaciones, "
        "y no se calcula si la cinta lo conserva sobre el metal."),
    "2 · Superconductor": (
        "Elige el metal. Su espín-órbita Ising empuja los dos espines en sentidos opuestos.",
        "Los contornos son los estados que forman pares, uno por espín. La cinta solo aprovecha "
        "la diferencia entre ambos. La línea de puntos es la dirección del cable: a 30° los dos "
        "contornos son simétricos y todo se cancela.",
        "Es una monocapa ideal: no incluye la onda de densidad de carga ni el resto del cristal."),
    "3 · Punto": (
        "Une la cinta y el superconductor en un nivel de Fermi y un giro concretos.",
        "Gap: energía que protege a los Majoranas (más es mejor). Longitud: lo que ocupa cada uno "
        "(menos es mejor). La fase (+1 o -1) se calcula con todas las bandas: dos tramos de fase "
        "opuesta atrapan un par.",
        "El acoplamiento de 20 meV viene de grafeno extendido sobre NbSe2, no de tu cinta. Usa "
        "«¿Depende de lo supuesto?» para ver si la fase aguanta."),
    "4 · Mapa": (
        "Repite el punto para muchos niveles de Fermi y giros.",
        "Azul y naranja son las fases -1 y +1; el gris claro, apareamiento casi nulo. Interesa una "
        "fila que tenga los dos colores intensos. Haz clic en el mapa para llevar ese punto a la "
        "página 3. La lista propone las mejores parejas de tramos.",
        "Las zonas blancas no tienen un solo canal. Una zona de pocos meV o de menos de 1° es muy "
        "difícil de fabricar."),
    "5 · Pared": (
        "Simula una cinta finita con dos tramos de distinto nivel de Fermi.",
        "Arriba, los niveles de energía: cerca de cero están los candidatos a Majorana. Abajo, "
        "dónde vive cada uno. Con signos opuestos deben aparecer dos en la frontera, además de los "
        "de los extremos.",
        "Usa la banda que cruza el nivel de Fermi, con las demás integradas. Comprueba siempre: más celdas, otro "
        "desorden, tramos iguales y espín-órbita a cero (ahí no debe quedar nada)."),
    "6 · Informe": (
        "Reúne lo calculado en esta sesión y lo guarda.",
        "El JSON guarda los datos de entrada y los resultados, y se puede volver a abrir. El CSV "
        "lleva el mapa a una hoja de cálculo.",
        ""),
}

#: Ayuda de cada campo y botón; la clave es el texto que se ve.
CAMPOS = {
    "Tipo": "Zigzag: los dos bordes magnéticos. Janus: uno solo. Archivo: tu propia estructura "
            "(extxyz de nanocarbon_lab o carbonforge, cif, xyz con celda).",
    "Filas": "Cadenas de carbono a lo ancho. En una Janus (n,2), es la n.",
    "Celdas": "Celdas zigzag por periodo. Con dopado, hay un dopante de cada tipo por periodo: más "
              "celdas es menos dopado.",
    "Dopado": "N en el borde inferior y B en el superior. Usa los parámetros de Hückel de tbkit, que "
              "son de libro, no ajustados a esta cinta.",
    "Salto t (eV)": "Salto entre carbonos vecinos. Fija la escala de las bandas; 2.7 a 2.9 es lo "
                    "habitual.",
    "Repulsión U (eV)": "Repulsión entre dos electrones en el mismo átomo. Causa el magnetismo. U ≈ t "
                        "reproduce los momentos de borde de DFT; a 0 no hay magnetismo.",
    "Campo (eV/Å)": "Campo eléctrico a lo ancho. En una zigzag separa los dos espines; una Janus no lo "
                    "necesita. 0.12 es enorme: 1.2 V/nm.",
    "Material": "NbSe2 es superconductor por sí solo. MoS2 y WS2 necesitan una puerta que los dope: su "
                "nivel de Fermi y su Δ son supuestos.",
    "Δ (meV)": "Gap del superconductor. Una monocapa de NbSe2 tiene unos 0.5 meV.",
    "Espín-órbita": "Desmárcalo para quitar el espín-órbita: es el control. Sin él no debe quedar "
                    "ningún gap inducido.",
    "Impurezas Γ (meV)": "Cuánto dispersan las impurezas del metal (ħ/2τ). No cambian su Δ, pero "
                         "borran los detalles finos en momento. Con 5 meV un electrón recorre unos 15 nm. "
                         "SUPUESTO: pruébalo entre 2 y 20.",
    "Acoplamiento (meV)": "Fuerza del salto entre la cinta y el metal, medida en el punto K del "
                          "grafeno. 20 meV es el valor de DFT para grafeno sobre NbSe2.",
    "Alcance (Å)": "Rapidez con que decae el salto con la distancia. SUPUESTO.",
    "Vπ / Vσ": "Razón entre las dos partes del salto pz-d. SUPUESTO.",
    "Nivel de Fermi (meV)": "Cuánto queda por debajo del tope de la banda de valencia. Se cambia con "
                            "una puerta o dopando.",
    "Giro (°)": "Ángulo entre la cinta y la fila de átomos metálicos. Girar 60° invierte el signo.",
    "Imán fuera del plano (°)": "Los dos Majoranas de la frontera solo están protegidos con el imán en "
                                "el plano. Inclínalo para ver cuánto se separan de cero.",
    "Dirección en el plano (°)": "Hacia dónde apunta el imán dentro del plano: 0 es a lo largo de la "
                                 "cinta. Sin Rashba no importa; con Rashba, 0 es lo mejor.",
    "Rashba (meV)": "Espín-órbita que crea el contacto en la cinta, por enlace C-C. SUPUESTO: "
                    "pruébalo entre 0 y 5.",
    "Niveles de": "Intervalo de niveles de Fermi del mapa, en meV bajo el tope de valencia.",
    "Giros de": "Intervalo de ángulos del mapa, en grados.",
    "Tramo izquierdo (meV)": "Nivel de Fermi del primer tramo.",
    "Tramo derecho (meV)": "Nivel de Fermi del segundo. Para atrapar un par, su fase debe ser la "
                           "contraria.",
    "Longitud (celdas)": "Celdas de toda la cinta. Alárgala hasta que los modos dejen de moverse.",
    "Transición (nm)": "Anchura del paso de un nivel al otro. Una puerta real no es un escalón.",
    "Desorden (meV)": "Energía al azar por celda, hasta ± este valor.",
    "Semilla": "Cambia el sorteo del desorden. Un resultado sólido no depende de ella.",
    "Calcular la cinta": "Resuelve el magnetismo y dibuja las bandas. Segundos.",
    "Ver el superconductor": "Dibuja sus contornos de Fermi, uno por espín.",
    "Calcular el punto": "Apareamiento, gap y longitud con estos valores. Unos segundos.",
    "¿Depende de lo supuesto?": "Repite el punto con otra forma del salto, otro acoplamiento y más "
                                "impurezas. Si la fase cambia, no te fíes de ella.",
    "Calcular el mapa": "Un cálculo por casilla: medio minuto o más.",
    "Simular la pared": "La primera vez calcula el apareamiento en toda la banda (medio minuto); luego, "
                        "cambiar tramos o desorden tarda un segundo.",
}

GLOSARIO = [
    ("Majorana", "Estado a energía cero que es su propia antipartícula. Dos separados guardan un bit "
                 "cuántico que el ruido local no puede leer ni cambiar."),
    ("Superconductor Ising", "Uno en el que el espín-órbita clava los espines hacia arriba o abajo, "
                             "según el momento del electrón."),
    ("Apareamiento inducido (D0)", "Lo superconductora que se vuelve la cinta por contacto. La parte que "
                                   "falta (normal) decide la fase junto con él."),
    ("Fase", "Cuántas vueltas da el hamiltoniano al recorrer la zona: un número entero que no puede "
             "cambiar sin que se cierre el gap. La diferencia entre dos tramos cuenta los Majoranas de "
             "su frontera."),
    ("Gap inducido", "Energía mínima para excitar la cinta. Si es cero, los Majoranas se deshacen."),
    ("Longitud (ξ)", "Distancia en la que decae un Majorana. Dos a menos de varias ξ se mezclan."),
    ("Un solo canal", "Una sola banda, de un solo espín, en el nivel de Fermi. Con dos, los Majoranas "
                      "se anulan por parejas."),
    ("Pared", "Frontera entre dos tramos. Si su fase es opuesta, atrapa dos Majoranas."),
    ("Protección", "Los dos de una pared comparten sitio y dependen de una simetría (espín en el plano, "
                   "sin corriente). No equivalen a dos Majoranas separados."),
]

#: Casos de partida del menú y de la portada.
EJEMPLOS = {
    "Janus sobre NbSe2 (el mejor caso)": (
        "Un solo borde magnético, sin campo ni dopantes. Tramos a 40 y 100 meV: par en la frontera.",
        {}),
    "Zigzag con campo eléctrico": (
        "La propuesta original con campo transversal: gap menor y Majoranas largos.",
        {"cinta": {"tipo": "zigzag", "filas": 3, "campo": 0.12}}),
    "Zigzag dopada solo con N": (
        "Un N cada 4 celdas en un borde: un solo canal magnético sin campo. Los parámetros del N son "
        "de libro.",
        {"cinta": {"tipo": "zigzag", "filas": 3, "celdas": 4, "dopado": "N"},
         "punto": {"d_meV": 40.0}}),
    "Janus girada 4°": (
        "La otra pareja que aguanta: tramos a 130 y 170 meV, con gaps parecidos.",
        {"punto": {"d_meV": 170.0, "giro": 4.0}, "pared": {"d1_meV": 130.0, "d2_meV": 170.0}}),
    "Imán inclinado 10°": (
        "El primer caso con el imán fuera del plano: uno de los dos niveles deja el cero.",
        {"punto": {"angulo": 10.0}}),
    "Rashba e imán perpendicular": (
        "Rashba de 2 meV con el imán en el plano pero cruzado a la cinta: el par se separa. Pon la "
        "dirección a 0 y vuelve a cero.",
        {"punto": {"azimut": 90.0, "rashba_meV": 2.0}}),
    "Control: sin espín-órbita": (
        "La misma Janus sobre un superconductor sin Ising. No debe salir gap ni modos cero.",
        {"superconductor": {"soc": 0.0}}),
    "Control: tramos iguales": (
        "La Janus con los dos tramos a 100 meV. Solo deben quedar los Majoranas de los extremos.",
        {"pared": {"d1_meV": 100.0, "d2_meV": 100.0}}),
    "Janus sobre WS2 dopado": (
        "Otro superconductor Ising. Su nivel de Fermi y su Δ son supuestos.",
        {"superconductor": {"clave": "WS2"}}),
}
