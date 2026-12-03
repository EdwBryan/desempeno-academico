"""Esquemas de entrada y salida. Sin rangos: los valores imposibles se limpian igual que en el notebook."""
from pydantic import BaseModel


class Estudiante(BaseModel):
    id: str | int | None = None
    edad: float | None = None
    sexo: str | None = None
    lugar_procedencia: str | None = None
    facultad: str | None = None
    nivel_socioeconomico: str | None = None
    primera_generacion: float | None = None
    financiamiento: str | None = None
    vive_con: str | None = None
    num_convivientes: float | None = None
    tiene_pareja: float | None = None
    tiene_hijos: float | None = None
    situacion_laboral: str | None = None
    horas_trabajo_sem: float | None = None
    transporte_propio: float | None = None
    tiempo_traslado_min: float | None = None
    acceso_internet: float | None = None
    promedio_secundaria: float | None = None
    nota_admision: float | None = None
    convencimiento_carrera: float | None = None
    horas_estudio_sem: float | None = None
    horas_sueno: float | None = None
    nivel_felicidad: float | None = None
    asistencia_4sem_pct: float | None = None


class SolicitudCohorte(BaseModel):
    estudiantes: list[Estudiante]


class ResultadoEstudiante(BaseModel):
    id: str
    probabilidad: float
    puesto: int
    nivel: int
    necesidades: list[str]
    modo: str
    servicios: list[str]
    bandera_cuidado: bool
    mensaje: str


class Respuesta(BaseModel):
    resultados: list[ResultadoEstudiante]
    advertencias: list[str]
    referencia: str
