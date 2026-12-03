"""Preparación de los datos de entrada del servicio.

Las funciones `limpiar`, `corregir_contradicciones` y `agregar_caracteristicas` son copia exacta
del código del notebook (secciones 4.1 y 4.2); el notebook las escribe aquí automáticamente.
"""
import numpy as np
import pandas as pd

PROCEDENCIAS = ["Trujillo", "Otra provincia de La Libertad", "Cajamarca", "Lambayeque",
                "Áncash", "Piura", "Lima", "Otro departamento"]
CANONICAS = {p.upper(): p for p in PROCEDENCIAS}

def corregir_contradicciones(d):
    # Resuelve respuestas contradictorias quedándose con la respuesta más específica
    d = d.copy()
    pareja = (d["vive_con"] == "Pareja") & (d["tiene_pareja"] == 0)
    d.loc[pareja, "tiene_pareja"] = 1                    # vivir con la pareja implica tenerla
    h = d["horas_trabajo_sem"]
    segun_horas = pd.Series(np.select([h == 0, h < 30], ["No trabaja", "Medio tiempo"], "Tiempo completo"),
                            index=d.index)
    laboral = h.notna() & (d["situacion_laboral"] != segun_horas)
    d.loc[laboral, "situacion_laboral"] = segun_horas[laboral]   # las horas son el dato más preciso
    solo = (d["vive_con"] == "Solo") & (d["num_convivientes"] > 0)
    d.loc[solo, "num_convivientes"] = 0                  # vivir solo implica 0 convivientes
    return d, {"tiene_pareja": int(pareja.sum()), "situacion_laboral": int(laboral.sum()),
               "num_convivientes": int(solo.sum())}

def limpiar(d, quitar_duplicados=True):
    # 1) duplicados exactos, 2) texto de procedencia, 3) valores imposibles a faltante, 4) contradicciones
    d = d.drop_duplicates().reset_index(drop=True) if quitar_duplicados else d.copy()
    d["lugar_procedencia"] = d["lugar_procedencia"].str.strip().str.upper().map(CANONICAS)
    edad_invalida = ~d["edad"].between(16, 60)
    estudio_invalido = d["horas_estudio_sem"] > 70
    d.loc[edad_invalida, "edad"] = np.nan
    d.loc[estudio_invalido, "horas_estudio_sem"] = np.nan
    d, corregidos = corregir_contradicciones(d)
    return d, {"edades": int(edad_invalida.sum()), "estudio": int(estudio_invalido.sum()), **corregidos}


def agregar_caracteristicas(d):
    d = d.copy()
    # Una procedencia desconocida (faltante o no reconocida) se toma como local: la mayoría de ingresantes es de Trujillo
    d["es_foraneo"] = (d["lugar_procedencia"].notna() & (d["lugar_procedencia"] != "Trujillo")).astype(int)
    d["foraneo_vive_solo"] = d["es_foraneo"] * (d["vive_con"] == "Solo")
    d["carga_semanal"] = d["horas_trabajo_sem"] + d["horas_estudio_sem"]
    d["ratio_estudio_trabajo"] = d["horas_estudio_sem"] / (d["horas_trabajo_sem"] + 1)
    d["log_horas_estudio"] = np.log1p(d["horas_estudio_sem"])
    d["desvio_sueno"] = (d["horas_sueno"] - 7.5).abs()
    d["exceso_trabajo"] = (d["horas_trabajo_sem"] - 20).clip(lower=0)
    return d


NUMERICAS = ["edad", "num_convivientes", "tiene_pareja", "tiene_hijos", "horas_trabajo_sem", "transporte_propio",
             "tiempo_traslado_min", "acceso_internet", "primera_generacion", "promedio_secundaria", "nota_admision",
             "convencimiento_carrera", "horas_estudio_sem", "horas_sueno", "nivel_felicidad", "asistencia_4sem_pct"]
TEXTO = ["sexo", "lugar_procedencia", "facultad", "nivel_socioeconomico", "financiamiento", "vive_con", "situacion_laboral"]


def preparar(df):
    """Convierte los tipos de la entrada (JSON o CSV) y aplica la limpieza y las variables derivadas del notebook."""
    d = df.copy()
    for c in NUMERICAS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in TEXTO:
        d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    d, _ = limpiar(d, quitar_duplicados=False)
    return agregar_caracteristicas(d)
