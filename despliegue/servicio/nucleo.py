"""Probabilidad de desaprobar, cola de prioridad y carga del sistema guardado (funciones de las secciones 6.4 y 6.5)."""
import os
from pathlib import Path

import joblib
import numpy as np

# Ruta por defecto anclada a este archivo (despliegue/servicio/nucleo.py -> carpeta del notebook)
RUTA_POR_DEFECTO = Path(__file__).resolve().parents[2] / "sistema_priorizacion.joblib"


def cargar_sistema(ruta=None):
    """Carga el sistema guardado. joblib ejecuta código al cargar: la ruta y el archivo deben estar protegidos."""
    ruta = ruta or os.environ.get("SISTEMA_PRIORIZACION") or RUTA_POR_DEFECTO
    return joblib.load(ruta)


def prob_desaprobar(pred, residuos, nota_aprobatoria=10.5):
    return (np.asarray(pred)[:, None] + np.asarray(residuos)[None, :] < nota_aprobatoria).mean(1)


def calcular_cortes(prob, capacidad):
    acumulado, cortes = 0.0, {}
    for nivel in (3, 2, 1):
        acumulado += capacidad[nivel]
        cortes[nivel] = float(np.quantile(prob, 1 - acumulado))
    return cortes


def asignar_nivel(prob, cortes):
    prob = np.asarray(prob)
    return np.select([prob >= cortes[3], prob >= cortes[2], prob >= cortes[1]], [3, 2, 1], 0)
