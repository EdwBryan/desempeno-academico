"""Pruebas del servicio de priorización (se ejecutan con pytest desde la carpeta del notebook o desde despliegue/)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from servicio.app import app
from servicio.preparacion import preparar

CARPETA = Path(__file__).resolve().parent.parent
BASE = {"edad": 19, "sexo": "Femenino", "lugar_procedencia": "Trujillo", "facultad": "Ingeniería",
        "nivel_socioeconomico": "C", "primera_generacion": 0, "financiamiento": "Solo familia", "vive_con": "Familia",
        "num_convivientes": 4, "tiene_pareja": 0, "tiene_hijos": 0, "situacion_laboral": "No trabaja",
        "horas_trabajo_sem": 0, "transporte_propio": 0, "tiempo_traslado_min": 30, "acceso_internet": 1,
        "promedio_secundaria": 15.0, "nota_admision": 13.0, "convencimiento_carrera": 4, "horas_estudio_sem": 15,
        "horas_sueno": 7.0, "nivel_felicidad": 7, "asistencia_4sem_pct": 93.8}


@pytest.fixture(scope="module")
def cliente():
    return TestClient(app)


@pytest.fixture(scope="module")
def cohorte():
    df = pd.read_csv(CARPETA / "cohorte_eval_cruda.csv")
    return json.loads(df.to_json(orient="records"))      # NaN -> null, como llegaría en JSON


def un_estudiante(cliente, **cambios):
    r = cliente.post("/estudiante", json={**BASE, **cambios})
    assert r.status_code == 200, r.text
    return r.json()["resultados"][0]


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok" and r.json()["version_modelo"]


def test_equivalencia_notebook(cliente, cohorte):
    ref = pd.read_csv(CARPETA / "referencia_eval.csv")
    estudiantes = [{**e, "id": str(e["id"])} for e in cohorte]
    res = cliente.post("/priorizar", json={"estudiantes": estudiantes}).json()["resultados"]
    prob = np.array([x["probabilidad"] for x in res]); nivel = np.array([x["nivel"] for x in res])
    assert [x["id"] for x in res] == [str(i) for i in ref["id"]]
    assert np.max(np.abs(prob - ref["prob_eval"].values)) < 1e-9
    assert (nivel == ref["nivel_eval"].values).all()


def test_capacidad(cliente, cohorte):
    res = cliente.post("/priorizar", json={"estudiantes": cohorte}).json()["resultados"]
    nivel = np.array([x["nivel"] for x in res])
    # tolerancia de 1 punto porcentual: varios estudiantes empatan en la probabilidad del corte
    for minimo, esperado in [(3, 0.10), (2, 0.20), (1, 0.40)]:
        assert abs((nivel >= minimo).mean() - esperado) <= 0.01


def test_faltantes(cliente):
    x = un_estudiante(cliente, horas_sueno=None, convencimiento_carrera=None)
    assert 0 <= x["probabilidad"] <= 1
    assert "Verificar en la entrevista" in x["mensaje"] and "Vocacional" in x["mensaje"] and "Bienestar emocional" in x["mensaje"]


def test_valores_imposibles(cliente):
    imposible = un_estudiante(cliente, edad=150, horas_estudio_sem=200)
    vacio = un_estudiante(cliente, edad=None, horas_estudio_sem=None)
    assert imposible["probabilidad"] == vacio["probabilidad"]


def test_esquema_invalido(cliente):
    r = cliente.post("/estudiante", json={**BASE, "nota_admision": "doce"})
    assert r.status_code == 422


def test_bandera_cuidado(cliente):
    x = un_estudiante(cliente, nivel_felicidad=2, promedio_secundaria=18.0)
    assert x["nivel"] == 0 and x["bandera_cuidado"]
    assert any("Psicopedagogía" in s and "bandera de cuidado" in s for s in x["servicios"])


def test_cohorte_pequena(cliente):
    r = cliente.post("/priorizar", json={"estudiantes": [BASE, {**BASE, "horas_trabajo_sem": 30}, {**BASE, "promedio_secundaria": 12}]}).json()
    assert len(r["resultados"]) == 3 and r["advertencias"]


def test_latencia(cliente, cohorte):
    t0 = time.perf_counter()
    r = cliente.post("/priorizar", json={"estudiantes": cohorte})
    assert r.status_code == 200 and time.perf_counter() - t0 < 2.0


def test_procedencia_desconocida(cliente):
    local = un_estudiante(cliente)["probabilidad"]
    assert un_estudiante(cliente, lugar_procedencia=None)["probabilidad"] == local
    assert un_estudiante(cliente, lugar_procedencia="Marte")["probabilidad"] == local
    X = preparar(pd.DataFrame([{**BASE, "lugar_procedencia": None}, {**BASE, "lugar_procedencia": "Marte"}]))
    assert (X["es_foraneo"] == 0).all()
