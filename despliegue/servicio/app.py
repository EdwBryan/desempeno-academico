"""API del sistema de priorización (FastAPI)."""
import pandas as pd
from fastapi import FastAPI

from .esquemas import Estudiante, Respuesta, ResultadoEstudiante, SolicitudCohorte
from .nucleo import cargar_sistema, prob_desaprobar
from .preparacion import preparar
from .reglas import ficha

SISTEMA = cargar_sistema()
app = FastAPI(title="Priorización temprana de ingresantes", version=SISTEMA.get("version", "1.0"))
MINIMO_COHORTE = 10


def _evaluar(estudiantes):
    df = pd.DataFrame([e.model_dump() for e in estudiantes])
    ids = [str(x) if x is not None else str(i) for i, x in enumerate(df.pop("id"))]
    X = preparar(df)[SISTEMA["columnas"]]
    prob = prob_desaprobar(SISTEMA["modelo"].predict(X), SISTEMA["residuos"], SISTEMA["nota_aprobatoria"])
    return X, prob, ids


def _resultados(fichas, prob, ids):
    # la probabilidad se devuelve sin redondear (la ficha la redondea para el mensaje)
    return [ResultadoEstudiante(id=ids[i], probabilidad=float(prob[i]), puesto=int(f["puesto"]), nivel=int(f["nivel"]),
                                necesidades=list(f["necesidades"]), modo=str(f["modo"]), servicios=list(f["servicios"]),
                                bandera_cuidado=bool(f["bandera_cuidado"]), mensaje=str(f["mensaje"]))
            for i, (_, f) in enumerate(fichas.iterrows())]


@app.get("/salud")
def salud():
    return {"estado": "ok", "version_modelo": SISTEMA.get("version", "1.0"),
            "fecha_entrenamiento": SISTEMA.get("fecha_entrenamiento"), "version_sklearn": SISTEMA.get("version_sklearn")}


@app.post("/priorizar", response_model=Respuesta)
def priorizar(solicitud: SolicitudCohorte):
    X, prob, ids = _evaluar(solicitud.estudiantes)
    fichas = ficha(X, prob, capacidad=SISTEMA["capacidad"])
    advertencias = [] if len(ids) >= MINIMO_COHORTE else [
        f"La cohorte tiene {len(ids)} estudiantes: con menos de {MINIMO_COHORTE}, los niveles por cupos no son representativos."]
    return Respuesta(resultados=_resultados(fichas, prob, ids), advertencias=advertencias, referencia="cohorte enviada")


@app.post("/estudiante", response_model=Respuesta)
def estudiante(e: Estudiante):
    X, prob, ids = _evaluar([e])
    fichas = ficha(X, prob, prob_referencia=SISTEMA["prob_referencia"], capacidad=SISTEMA["capacidad"])
    return Respuesta(resultados=_resultados(fichas, prob, ids), advertencias=[],
                     referencia="puesto estimado frente a la cohorte de desarrollo")
