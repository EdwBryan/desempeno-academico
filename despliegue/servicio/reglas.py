"""Reglas de derivación y ficha para el tutor.

`ACCION`, `REGLAS`, `BANDERA_CUIDADO`, `detectar_necesidades` y `ficha` son copia del código del notebook
(secciones 6.4.3 y 9.2); `ficha` recibe además la capacidad como argumento.
"""
import numpy as np
import pandas as pd

from .nucleo import asignar_nivel, calcular_cortes

ACCION = {3: "Prioridad alta: entrevista individual con tutor en la semana 5 y plan de acompañamiento",
          2: "Prioridad media: tutoría grupal y seguimiento quincenal",
          1: "Vigilancia: mensaje de contacto y revisión tras la primera evaluación parcial",
          0: "Sin acción académica: se informa de los servicios disponibles"}

REGLAS = {
    "Académica": dict(
        servicio="Tutoría académica y reforzamiento",
        columnas=["asistencia_4sem_pct", "horas_estudio_sem"],
        condicion=lambda d: (d["asistencia_4sem_pct"] < 80) | (d["horas_estudio_sem"] < 6),
        detalle=lambda r: [t for c, t in [(r["asistencia_4sem_pct"] < 80, f"asistió al {r['asistencia_4sem_pct']:.0f} % de las sesiones"),
                                          (r["horas_estudio_sem"] < 6, f"estudia {r['horas_estudio_sem']:.0f} h por semana")] if c]),
    "Vocacional": dict(
        servicio="Orientación vocacional",
        columnas=["convencimiento_carrera"],
        condicion=lambda d: d["convencimiento_carrera"] <= 2,
        detalle=lambda r: [f"convencimiento con la carrera de {r['convencimiento_carrera']:.0f} sobre 5"]),
    "Económica-laboral": dict(
        servicio="Bienestar: becas y apoyo económico",
        columnas=["horas_trabajo_sem", "financiamiento", "acceso_internet", "nivel_socioeconomico"],
        condicion=lambda d: (d["horas_trabajo_sem"] >= 20) | (d["financiamiento"] == "Crédito u otro")
                            | ((d["acceso_internet"] == 0) & d["nivel_socioeconomico"].isin(["D", "E"])),
        detalle=lambda r: [t for c, t in [(r["horas_trabajo_sem"] >= 20, f"trabaja {r['horas_trabajo_sem']:.0f} h por semana"),
                                          (r["financiamiento"] == "Crédito u otro", "depende de un crédito"),
                                          (r["acceso_internet"] == 0 and r["nivel_socioeconomico"] in ("D", "E"),
                                           f"sin internet en casa (NSE {r['nivel_socioeconomico']})")] if c]),
    "Adaptación y conciliación": dict(
        servicio="Consejería de adaptación y tutoría de pares",
        columnas=["foraneo_vive_solo", "tiempo_traslado_min", "tiene_hijos"],
        condicion=lambda d: (d["foraneo_vive_solo"] == 1) | (d["tiempo_traslado_min"] >= 60) | (d["tiene_hijos"] == 1),
        detalle=lambda r: [t for c, t in [(r["foraneo_vive_solo"] == 1, "foráneo que vive solo"),
                                          (r["tiempo_traslado_min"] >= 60, f"tarda {r['tiempo_traslado_min']:.0f} min en llegar"),
                                          (r["tiene_hijos"] == 1, "tiene hijos")] if c]),
    "Bienestar emocional": dict(
        servicio="Psicopedagogía y bienestar",
        columnas=["nivel_felicidad", "horas_sueno"],
        condicion=lambda d: (d["nivel_felicidad"] <= 4) | (d["horas_sueno"] <= 5),
        detalle=lambda r: [t for c, t in [(r["nivel_felicidad"] <= 4, f"felicidad de {r['nivel_felicidad']:.0f} sobre 10"),
                                          (r["horas_sueno"] <= 5, f"duerme {r['horas_sueno']:g} h")] if c]),
}
BANDERA_CUIDADO = lambda d: d["nivel_felicidad"] <= 3

def detectar_necesidades(X_):
    nec = pd.DataFrame({n: r["condicion"](X_).fillna(False).astype(bool) for n, r in REGLAS.items()}, index=X_.index)
    faltan = pd.DataFrame({n: X_[r["columnas"]].isna().any(axis=1) & ~nec[n] for n, r in REGLAS.items()}, index=X_.index)
    return nec, faltan


def ficha(X_, prob, prob_referencia=None, *, capacidad):
    # prob_referencia: probabilidades de la cohorte con la que se calcula el puesto en la cola
    ref = prob if prob_referencia is None else prob_referencia
    nivel = asignar_nivel(prob, calcular_cortes(ref, capacidad))
    nec, faltan = detectar_necesidades(X_)
    bandera = BANDERA_CUIDADO(X_).fillna(False).values
    psico = REGLAS["Bienestar emocional"]["servicio"]
    filas = []
    for i, idx in enumerate(X_.index):
        lista = [n for n in REGLAS if nec.loc[idx, n]]
        servicios = [REGLAS[n]["servicio"] for n in lista]
        sin_dato = [n for n in REGLAS if faltan.loc[idx, n]]
        k = int(nivel[i]); puesto = int((ref > prob[i]).sum()) + 1
        if k >= 2:
            deriva, modo = servicios or ["Tutoría académica (sin necesidad declarada: explorar en la entrevista)"], "Derivar a"
        elif k == 1:
            deriva, modo = servicios, "Informar de"
        else:
            deriva, modo = [], ""
        if bandera[i] and not (modo == "Derivar a" and psico in deriva):
            deriva = [psico + " (bandera de cuidado)"] + [s for s in deriva if s != psico]
            modo = "Derivar a" if k == 0 else modo
        fila_x = X_.loc[idx]
        partes = [f"Puesto {puesto} de {len(ref)} · Nivel {k} · {100 * prob[i]:.0f} % de probabilidad de desaprobar.",
                  f"{ACCION[k]}."]
        if lista:
            partes.append("Necesidades: " + "; ".join(f"{n} ({', '.join(REGLAS[n]['detalle'](fila_x))})" for n in lista) + ".")
        if deriva and modo:
            partes.append(f"{modo}: " + ", ".join(deriva) + ".")
        if sin_dato:
            partes.append("Verificar en la entrevista (faltan datos): " + ", ".join(sin_dato) + ".")
        partes.append("La decisión final corresponde al equipo de tutoría o bienestar.")
        filas.append({"puesto": puesto, "prob_desaprobar": round(float(prob[i]), 3), "nivel": k, "necesidades": lista,
                      "modo": modo or "Ninguna", "servicios": deriva, "bandera_cuidado": bool(bandera[i]),
                      "mensaje": "\n".join(partes)})
    return pd.DataFrame(filas, index=X_.index)
