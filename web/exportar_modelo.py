"""Exporta el sistema guardado (sistema_priorizacion.joblib) a web/modelo_datos.js para la página estática.

El modelo es lineal (Elastic Net), así que basta con exportar los parámetros del preprocesamiento, los
coeficientes y los errores de referencia; web/modelo.js repite el cálculo en el navegador.
Ejecutar desde la raíz del repositorio, después del notebook:  python web/exportar_modelo.py
Comprobar después:  node web/verificar.js
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "despliegue"))
from servicio.nucleo import cargar_sistema  # noqa: E402
from servicio.preparacion import NUMERICAS, TEXTO, preparar  # noqa: E402

DERIVADAS = {"es_foraneo": "lugar_procedencia", "foraneo_vive_solo": "lugar_procedencia",
             "carga_semanal": "horas_trabajo_sem", "exceso_trabajo": "horas_trabajo_sem",
             "ratio_estudio_trabajo": "horas_estudio_sem", "log_horas_estudio": "horas_estudio_sem",
             "desvio_sueno": "horas_sueno"}


def lista(a):
    return [x.item() if hasattr(x, "item") else x for x in np.asarray(a, dtype=object)]


def main():
    s = cargar_sistema(RAIZ / "sistema_priorizacion.joblib")
    prep, est = s["modelo"].named_steps["prep"], s["modelo"].named_steps["modelo"]
    bloques = {}
    for nombre, tr, cols in prep.transformers_:
        if nombre == "num":
            imp, esc = tr.named_steps["imputar"], tr.named_steps["escalar"]
            bloques[nombre] = dict(columnas=cols, mediana=lista(imp.statistics_), media=lista(esc.mean_), escala=lista(esc.scale_))
        elif nombre == "bin":
            bloques[nombre] = dict(columnas=cols, moda=lista(tr.statistics_))
        elif nombre == "ord":
            imp, cod, esc = tr.named_steps["imputar"], tr.named_steps["codificar"], tr.named_steps["escalar"]
            bloques[nombre] = dict(columnas=cols, moda=lista(imp.statistics_), categorias=[lista(c) for c in cod.categories_],
                                   media=lista(esc.mean_), escala=lista(esc.scale_))
        elif nombre == "nom":
            imp, cod = tr.named_steps["imputar"], tr.named_steps["codificar"]
            descartada = [None if d is None else int(d) for d in (cod.drop_idx_ if cod.drop_idx_ is not None else [None] * len(cols))]
            bloques[nombre] = dict(columnas=cols, moda=lista(imp.statistics_), categorias=[lista(c) for c in cod.categories_],
                                   descartada=descartada)
        else:
            raise ValueError(f"Bloque no previsto: {nombre}")

    columnas = s["columnas"]
    salidas = prep.get_feature_names_out()

    def variable(nombre):
        base = nombre.split("__", 1)[1]
        if base in columnas:
            return DERIVADAS.get(base, base)
        return next(c for c in bloques["nom"]["columnas"] if base.startswith(c + "_"))

    # Referencia para las explicaciones: la cohorte de desarrollo, como en la sección 8.3
    dev = pd.read_csv(RAIZ / "encuesta_desempeno_academico.csv").drop_duplicates()
    Xdev = preparar(dev[NUMERICAS + TEXTO])[columnas]
    Z = prep.transform(Xdev)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)

    datos = dict(
        version=s.get("version", "1.0"), fecha_entrenamiento=s.get("fecha_entrenamiento"),
        version_sklearn=s.get("version_sklearn"), nota_aprobatoria=float(s["nota_aprobatoria"]),
        capacidad={str(k): float(v) for k, v in s["capacidad"].items()},
        bloques=bloques, salidas=list(salidas), coeficientes=lista(est.coef_), intercepto=float(est.intercept_),
        residuos=lista(s["residuos"]), prob_referencia=lista(s["prob_referencia"]),
        media_referencia=lista(Z.mean(0)), variable_de_salida=[variable(n) for n in salidas],
    )
    destino = RAIZ / "web" / "modelo_datos.js"
    destino.write_text("// Generado por web/exportar_modelo.py a partir de sistema_priorizacion.joblib. No editar a mano.\n"
                       "window.MODELO_DATOS = " + json.dumps(datos, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Escrito {destino.relative_to(RAIZ)} ({destino.stat().st_size / 1024:.0f} KB): {len(salidas)} columnas, "
          f"{len(datos['residuos'])} residuos")


if __name__ == "__main__":
    main()
