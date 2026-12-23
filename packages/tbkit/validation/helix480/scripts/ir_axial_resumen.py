"""Resumen del IR axial de la hélice de 480 átomos (pristine y cuatro dopantes).

Lee validation/helix480/ir_axial/NOMBRE.json, NOMBRE_lineas.csv y NOMBRE_modos.json
(control modo a modo de la columna z) y escribe:

    validation/helix480/ir_axial/resumen.json
    validation/helix480/ir_axial/RESUMEN.md
    validation/helix480/ir_axial/NOMBRE_lineas_corregidas.csv  (z exacta en los modos controlados)

Uso (desde packages/tbkit):
    python validation/helix480/scripts/ir_axial_resumen.py
"""
import json
from pathlib import Path

import numpy as np

# --- Casos y rutas -----------------------------------------------------------------------
CARPETA = Path("validation/helix480/ir_axial")
CASOS = [
    ("pristine", "Pristine"),
    ("grafitico_g024", "N grafítico"),
    ("amina_a031_h037", "Amina"),
    ("piridinico_p037_038", "Piridínico (4N)"),
    ("pentagono_q029_034_030", "N en pentágono"),
]
TOLERANCIA = 0.10  # desviación relativa aceptada de la z incrustada frente a la exacta


# --- Control z: comparar exacta con incrustada en los picos controlados -------------------
def control_z(modos):
    filas = []
    for m in modos:
        ex, inc = m["ir_z_exacta"], m["ir_z_incrustada"]
        filas.append({"modo": m["modo"], "cm1": round(m["cm1"], 1),
                      "z_exacta": round(ex, 2), "z_incrustada": round(inc, 2),
                      "desviacion": round(inc / ex - 1.0, 3),
                      "xy": round(m["ir_xy_exacta"], 2)})
    dentro = sum(abs(f["desviacion"]) <= TOLERANCIA for f in filas)
    return filas, dentro


# --- Líneas corregidas: z exacta en lugar de la incrustada donde se midió -----------------
def corregir(nombre, modos):
    datos = np.loadtxt(CARPETA / f"{nombre}_lineas.csv", delimiter=",", skiprows=1)
    for m in modos:
        i = int(np.argmin(np.abs(datos[:, 0] - m["cm1"])))
        if abs(datos[i, 0] - m["cm1"]) > 0.05:
            raise ValueError(f"{nombre}: el modo {m['modo']} no está en las líneas")
        datos[i, 2] = m["ir_z_exacta"]
        datos[i, 3] = datos[i, 1] + datos[i, 2]
    np.savetxt(CARPETA / f"{nombre}_lineas_corregidas.csv", datos, delimiter=",",
               header="cm1,ir_xy_km_mol,ir_z_km_mol,ir_total_km_mol", comments="")
    return datos


# --- Recorrer los casos ------------------------------------------------------------------
def main():
    resumen = {"tolerancia_z": TOLERANCIA, "casos": {}}
    md = ["# IR axial de la hélice de 480 átomos", "",
          "Generado por `scripts/ir_axial_resumen.py`; no editar a mano.", "",
          "xy: cargas de Born por campo (molécula entera, exactas). z: fase de Berry (nk 4) "
          "con incrustación de 6 Å alrededor del N; sus 10 picos mayores se recalculan "
          "desplazando la hélice entera a lo largo del modo (z exacta).", "",
          "| Sistema | IR xy (km/mol) | IR z (km/mol) | residuo regla suma z (e) | "
          "picos z dentro del ±10 % | peor pico z |",
          "|---|---|---|---|---|---|"]
    detalle = []
    for nombre, etiqueta in CASOS:
        base = json.loads((CARPETA / f"{nombre}.json").read_text())
        caso = {"etiqueta": etiqueta,
                "ir_xy_km_mol": round(base["ir_total_xy_km_mol"], 1),
                "residuo_regla_suma_e": round(base["residuo_regla_suma_e"], 3)}
        ruta = CARPETA / f"{nombre}_modos.json"
        if ruta.exists():
            modos = json.loads(ruta.read_text())["modos"]
            filas, dentro = control_z(modos)
            datos = corregir(nombre, modos)
            caso.update(ir_z_km_mol=round(float(datos[:, 2].sum()), 1),
                        ir_z_incrustada_km_mol=round(base["ir_total_z_km_mol"], 1),
                        control_z=filas, picos_dentro=dentro)
            peor = max(filas, key=lambda f: abs(f["desviacion"]))
            texto_peor = f"{peor['cm1']} cm⁻¹: {peor['desviacion']:+.0%}"
            texto_dentro = f"{dentro}/{len(filas)}"
            detalle += ["", f"## {etiqueta}", "",
                        "| cm⁻¹ | z exacta | z incrustada | desviación | xy |",
                        "|---|---|---|---|---|"]
            detalle += [f"| {f['cm1']} | {f['z_exacta']} | {f['z_incrustada']} | "
                        f"{f['desviacion']:+.0%} | {f['xy']} |" for f in filas]
        else:
            # Pristine: filas propias en todos los átomos (tornillo), sin incrustación
            caso["ir_z_km_mol"] = round(base["ir_total_z_km_mol"], 1)
            texto_peor, texto_dentro = "— (sin incrustación)", "—"
        resumen["casos"][nombre] = caso
        md.append(f"| {etiqueta} | {caso['ir_xy_km_mol']} | {caso['ir_z_km_mol']} | "
                  f"{caso['residuo_regla_suma_e']} | {texto_dentro} | {texto_peor} |")
    md += ["", "IR z de los dopados: suma con la z exacta en los 10 picos controlados y la "
           "incrustada en el resto (archivos `*_lineas_corregidas.csv`)."] + detalle
    (CARPETA / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    (CARPETA / "RESUMEN.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:14]))


if __name__ == "__main__":
    main()
