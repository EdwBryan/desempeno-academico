"""Interfaz web del sistema de priorización temprana de ingresantes en riesgo académico.

Usa el mismo modelo (sistema_priorizacion.joblib) y el mismo código del servicio (despliegue/servicio)
que genera el notebook. Esta interfaz solo agrega los formularios y la presentación de resultados.

Ejecutar en una computadora:  pip install -r requirements.txt  y luego  python app.py
"""
import sys
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "despliegue"))
from servicio.nucleo import cargar_sistema, prob_desaprobar  # noqa: E402
from servicio.preparacion import NUMERICAS, PROCEDENCIAS, TEXTO, preparar  # noqa: E402
from servicio.reglas import ACCION, REGLAS, ficha  # noqa: E402

SISTEMA = cargar_sistema(RAIZ / "sistema_priorizacion.joblib")
MODELO, COLUMNAS = SISTEMA["modelo"], SISTEMA["columnas"]
CAPACIDAD, NOTA_APROBATORIA = SISTEMA["capacidad"], SISTEMA["nota_aprobatoria"]
EJEMPLO_COHORTE = RAIZ / "despliegue" / "cohorte_eval_cruda.csv"
VARIABLES = NUMERICAS + TEXTO  # las 23 respuestas de la encuesta y la asistencia

FACULTADES = ["Ingeniería", "Ciencias de la Salud", "Ciencias Económicas", "Derecho y Ciencias Políticas",
              "Educación y Humanidades", "Arquitectura y Urbanismo"]
FINANCIAMIENTO = ["Solo familia", "Familia y trabajo", "Beca", "Crédito u otro"]
VIVE_CON = ["Familia", "Solo", "Compañeros", "Pareja"]
NSE = ["A", "B", "C", "D", "E"]
SESIONES_4SEM = 16  # sesiones de clase en las primeras cuatro semanas (sección 3.2)


# ---------------------------------------------------------------------------------------------
# Explicación individual: SHAP de un modelo lineal = coeficiente × (valor − media de referencia),
# sumado por variable de la encuesta, igual que en la sección 8.3 del notebook.
# ---------------------------------------------------------------------------------------------
PREP, ESTIMADOR = MODELO.named_steps["prep"], MODELO.named_steps["modelo"]
DERIVADAS = {"es_foraneo": "lugar_procedencia", "foraneo_vive_solo": "lugar_procedencia",
             "carga_semanal": "horas_trabajo_sem", "exceso_trabajo": "horas_trabajo_sem",
             "ratio_estudio_trabajo": "horas_estudio_sem", "log_horas_estudio": "horas_estudio_sem",
             "desvio_sueno": "horas_sueno"}
NOMINALES = ["sexo", "lugar_procedencia", "facultad", "vive_con", "financiamiento"]


def _variable_de_salida(nombre):
    base = nombre.split("__", 1)[1]
    if base in COLUMNAS:
        return DERIVADAS.get(base, base)
    return next(c for c in NOMINALES if base.startswith(c + "_"))  # columnas one-hot


def _densa(M):
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M)


VAR_DE_SALIDA = np.array([_variable_de_salida(s) for s in PREP.get_feature_names_out()])
# Referencia: la cohorte de desarrollo (la encuesta con la que se entrenó el modelo)
_dev = pd.read_csv(RAIZ / "encuesta_desempeno_academico.csv").drop_duplicates()
MEDIA_REFERENCIA = _densa(PREP.transform(preparar(_dev[VARIABLES])[COLUMNAS])).mean(0)
del _dev

NOMBRES = {
    "edad": "Edad", "sexo": "Sexo", "lugar_procedencia": "Procedencia", "facultad": "Facultad",
    "nivel_socioeconomico": "Nivel socioeconómico", "primera_generacion": "Primera generación universitaria",
    "financiamiento": "Financiamiento", "vive_con": "Con quién vive", "num_convivientes": "Personas con las que vive",
    "tiene_pareja": "Tiene pareja", "tiene_hijos": "Tiene hijos", "situacion_laboral": "Situación laboral",
    "horas_trabajo_sem": "Horas de trabajo por semana", "transporte_propio": "Transporte propio",
    "tiempo_traslado_min": "Tiempo de traslado", "acceso_internet": "Internet en casa",
    "promedio_secundaria": "Promedio de secundaria", "nota_admision": "Nota de admisión",
    "convencimiento_carrera": "Convencimiento con la carrera", "horas_estudio_sem": "Horas de estudio por semana",
    "horas_sueno": "Horas de sueño", "nivel_felicidad": "Nivel de felicidad",
    "asistencia_4sem_pct": "Asistencia de las primeras 4 semanas",
}


def _valor_legible(var, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "sin dato"
    if var in ("primera_generacion", "tiene_pareja", "tiene_hijos", "transporte_propio", "acceso_internet"):
        return "sí" if v == 1 else "no"
    formatos = {"asistencia_4sem_pct": "{:.0f} %", "tiempo_traslado_min": "{:.0f} min", "horas_trabajo_sem": "{:.0f} h",
                "horas_estudio_sem": "{:.0f} h", "horas_sueno": "{:g} h", "edad": "{:.0f} años",
                "convencimiento_carrera": "{:.0f} de 5", "nivel_felicidad": "{:.0f} de 10",
                "promedio_secundaria": "{:.1f}", "nota_admision": "{:.1f}", "num_convivientes": "{:.0f}"}
    return formatos[var].format(v) if var in formatos else str(v)


def contribuciones(X):
    """Puntos de nota que cada variable suma o resta frente a un estudiante promedio de la cohorte de desarrollo."""
    z = _densa(PREP.transform(X))[0]
    por_salida = ESTIMADOR.coef_ * (z - MEDIA_REFERENCIA)
    return pd.Series(por_salida).groupby(VAR_DE_SALIDA).sum()


# ---------------------------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------------------------
def _evaluar(df):
    X = preparar(df)[COLUMNAS]
    pred = MODELO.predict(X)
    return X, pred, prob_desaprobar(pred, SISTEMA["residuos"], NOTA_APROBATORIA)


VEREDICTO = {
    3: ("Sí: necesita tutoría", "Prioridad alta", "alta"),
    2: ("Sí: necesita tutoría", "Prioridad media", "media"),
    1: ("Por ahora no: en vigilancia", "Seguimiento ligero", "vigilancia"),
    0: ("No necesita tutoría académica", "Sin acción académica", "ninguna"),
}


def _tarjeta(nivel, prob, pred, puesto, total, bandera):
    titulo, subtitulo, clase = VEREDICTO[nivel]
    lo, hi = np.quantile(pred + np.asarray(SISTEMA["residuos"]), [0.1, 0.9])
    cuidado = ("<div class='aviso-cuidado'>Bandera de cuidado: felicidad de 3 o menos. "
               "Se deriva a psicopedagogía aunque el riesgo académico sea bajo.</div>") if bandera else ""
    return f"""
<div class='tarjeta nivel-{clase}'>
  <div class='veredicto'>{titulo}</div>
  <div class='subtitulo'>{subtitulo} · nivel {nivel} de 3</div>
  <div class='barra'><div class='relleno' style='width:{100 * prob:.0f}%'></div></div>
  <div class='cifras'>
    <div><span class='num'>{100 * prob:.0f} %</span><span class='etq'>probabilidad de desaprobar el primer ciclo</span></div>
    <div><span class='num'>{puesto} de {total}</span><span class='etq'>puesto en la cola de prioridad
      (dentro del {max(1, round(100 * puesto / total))} % con más riesgo)</span></div>
    <div><span class='num'>{float(pred[0]):.1f}</span><span class='etq'>promedio estimado (8 de cada 10 casos entre {lo:.1f} y {hi:.1f})</span></div>
  </div>
  <div class='accion'>{ACCION[nivel]}.</div>
  {cuidado}
</div>"""


def _factores_html(contrib, fila):
    contrib = contrib[contrib.abs() >= 0.05].sort_values()
    if contrib.empty:
        return "<p class='nota'>Ninguna respuesta se aleja lo suficiente del estudiante promedio.</p>"
    riesgo = contrib[contrib < 0].head(5)
    protege = contrib[contrib > 0].sort_values(ascending=False).head(5)
    escala = max(contrib.abs().max(), 0.5)

    def lista(serie, clase):
        if serie.empty:
            return "<p class='nota'>Ninguna.</p>"
        filas = "".join(
            f"<div class='factor'><div class='fnombre'>{NOMBRES[v]}: <b>{_valor_legible(v, fila[v])}</b></div>"
            f"<div class='fbarra'><div class='{clase}' style='width:{100 * abs(c) / escala:.0f}%'></div></div>"
            f"<div class='fvalor'>{c:+.2f}</div></div>" for v, c in serie.items())
        return filas
    return (f"<div class='factores'><h4>Aumentan el riesgo</h4>{lista(riesgo, 'neg')}"
            f"<h4>Lo protegen</h4>{lista(protege, 'pos')}"
            "<p class='nota'>Puntos de nota que cada respuesta resta o suma frente a un ingresante promedio "
            "(valores SHAP del modelo lineal, como en la sección 8.3 del informe).</p></div>")


def evaluar_estudiante(edad, sexo, procedencia, facultad, nse, primera_gen, financiamiento, vive_con, convivientes,
                       pareja, hijos, horas_trabajo, transporte, traslado, internet, secundaria, admision,
                       convencimiento, estudio, sueno, felicidad, sesiones):
    fila = {
        "edad": edad, "sexo": sexo, "lugar_procedencia": procedencia, "facultad": facultad,
        "nivel_socioeconomico": nse, "primera_generacion": int(primera_gen), "financiamiento": financiamiento,
        "vive_con": vive_con, "num_convivientes": convivientes, "tiene_pareja": int(pareja), "tiene_hijos": int(hijos),
        # la situación laboral se deduce de las horas, igual que la corrección de la sección 4.1
        "situacion_laboral": "No trabaja" if horas_trabajo == 0 else ("Medio tiempo" if horas_trabajo < 30 else "Tiempo completo"),
        "horas_trabajo_sem": horas_trabajo, "transporte_propio": int(transporte), "tiempo_traslado_min": traslado,
        "acceso_internet": int(internet), "promedio_secundaria": secundaria, "nota_admision": admision,
        "convencimiento_carrera": convencimiento, "horas_estudio_sem": estudio, "horas_sueno": sueno,
        "nivel_felicidad": felicidad, "asistencia_4sem_pct": round(100 * sesiones / SESIONES_4SEM, 1),
    }
    X, pred, prob = _evaluar(pd.DataFrame([fila]))
    ref = np.asarray(SISTEMA["prob_referencia"])
    f = ficha(X, prob, prob_referencia=ref, capacidad=CAPACIDAD).iloc[0]
    tarjeta = _tarjeta(int(f["nivel"]), float(prob[0]), pred, int(f["puesto"]), len(ref), bool(f["bandera_cuidado"]))
    return tarjeta, _ficha_markdown(f, X.iloc[0], len(ref)), _factores_html(contribuciones(X), X.iloc[0])


def _ficha_markdown(f, fila, total):
    """La ficha de la sección 9.2, en listas (el texto de cada necesidad sale de las mismas reglas)."""
    partes = ["### Ficha para el tutor"]
    if f["necesidades"]:
        partes.append("**Necesidades detectadas**\n\n" + "\n".join(
            f"- **{n}:** {', '.join(REGLAS[n]['detalle'](fila))}" for n in f["necesidades"]))
    else:
        partes.append("**Necesidades detectadas:** ninguna.")
    if f["servicios"]:
        partes.append(f"**{f['modo']}**\n\n" + "\n".join(f"- {s}" for s in f["servicios"]))
    verificar = [ln for ln in f["mensaje"].split("\n") if ln.startswith("Verificar en la entrevista")]
    partes += [f"**{ln}**" for ln in verificar]
    partes.append(f"*La decisión final corresponde al equipo de tutoría o bienestar. El puesto se calcula frente a "
                  f"los {total} ingresantes de la cohorte de desarrollo.*")
    return "\n\n".join(partes)


# ---------------------------------------------------------------------------------------------
# Cohorte completa (archivo CSV)
# ---------------------------------------------------------------------------------------------
def evaluar_cohorte(archivo):
    if archivo is None:
        raise gr.Error("Primero sube un archivo CSV o usa la cohorte de ejemplo.")
    try:
        df = pd.read_csv(archivo)
    except Exception as e:  # archivo dañado o con otro formato
        raise gr.Error(f"No se pudo leer el archivo como CSV: {e}")
    faltan = [c for c in VARIABLES if c not in df.columns]
    if faltan:
        raise gr.Error("Faltan estas columnas: " + ", ".join(faltan) + ". Descarga la plantilla para ver el formato.")
    if df.empty:
        raise gr.Error("El archivo no tiene estudiantes.")
    ids = df["id"].astype(str) if "id" in df.columns else pd.Series(range(1, len(df) + 1)).astype(str)
    X, _, prob = _evaluar(df[VARIABLES].reset_index(drop=True))
    f = ficha(X, prob, capacidad=CAPACIDAD)
    tabla = pd.DataFrame({
        "Puesto": f["puesto"].values, "ID": ids.values, "Riesgo (%)": np.round(100 * prob, 1),
        "Nivel": f["nivel"].values, "¿Tutoría?": [VEREDICTO[k][0] for k in f["nivel"]],
        "Derivar o informar": [", ".join(s) for s in f["servicios"]],
        "Cuidado": np.where(f["bandera_cuidado"], "Sí", ""),
    }).sort_values("Puesto", kind="stable")
    conteo = tabla["Nivel"].value_counts().reindex([3, 2, 1, 0], fill_value=0)
    resumen = (f"**{len(tabla)} estudiantes.** Nivel 3 (prioridad alta): {conteo[3]} · Nivel 2 (prioridad media): {conteo[2]} "
               f"· Nivel 1 (vigilancia): {conteo[1]} · Nivel 0: {conteo[0]}.\n\n"
               f"Los niveles reparten los cupos de tutoría en la cohorte que subiste: 10 % de prioridad alta, "
               f"10 % de prioridad media y 20 % de vigilancia. «Riesgo» es la probabilidad de desaprobar el ciclo; "
               f"«Cuidado» marca la bandera de bienestar (felicidad de 3 o menos).")
    if len(tabla) < 10:
        resumen += ("\n\n**Advertencia:** con menos de 10 estudiantes los niveles por cupos no son representativos; "
                    "para un caso suelto usa la pestaña «Un estudiante».")
    salida = Path(tempfile.mkdtemp()) / "priorizacion_cohorte.csv"
    tabla.to_csv(salida, index=False, encoding="utf-8-sig")
    return resumen, tabla, gr.update(value=str(salida), visible=True)


# ---------------------------------------------------------------------------------------------
# Ejemplos para el formulario (mismo orden que las entradas)
# ---------------------------------------------------------------------------------------------
EJEMPLOS = {
    "bajo": [19, "Femenino", "Trujillo", "Ingeniería", "C", False, "Solo familia", "Familia", 4, False, False, 0,
             False, 30, True, 15.0, 13.0, 4, 15, 7.0, 7, 15],
    "medio": [19, "Femenino", "Trujillo", "Ciencias de la Salud", "C", True, "Familia y trabajo", "Familia", 5, False,
              False, 12, False, 50, True, 13.2, 11.5, 3, 9, 6.0, 6, 13],
    "alto": [18, "Masculino", "Cajamarca", "Ingeniería", "D", True, "Familia y trabajo", "Solo", 0, False, False, 24,
             False, 45, False, 12.4, 10.6, 2, 6, 5.0, 5, 11],
}

CSS = """
.aviso {border-left: 4px solid #c27c0e; background: rgba(194,124,14,.10); padding: 10px 14px; border-radius: 6px;}
.tarjeta {border-radius: 10px; padding: 18px 20px; border: 1px solid var(--border-color-primary);
          background: var(--block-background-fill); border-left-width: 8px;}
.tarjeta.nivel-alta {border-left-color: #c0392b;} .tarjeta.nivel-media {border-left-color: #d9822b;}
.tarjeta.nivel-vigilancia {border-left-color: #c9a227;} .tarjeta.nivel-ninguna {border-left-color: #2e8b57;}
.veredicto {font-size: 1.6em; font-weight: 700; line-height: 1.2;}
.subtitulo {opacity: .8; margin: 2px 0 12px;}
.barra {height: 10px; border-radius: 5px; background: var(--border-color-primary); overflow: hidden; margin-bottom: 12px;}
.relleno {height: 100%; background: var(--body-text-color); opacity: .65;}
.cifras {display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 12px;}
.cifras > div {flex: 1 1 140px;}
.num {display: block; font-size: 1.35em; font-weight: 700;}
.etq {font-size: .85em; opacity: .8;}
.accion {font-weight: 600;}
.aviso-cuidado {margin-top: 10px; padding: 8px 10px; border-radius: 6px; background: rgba(192,57,43,.12);}
.factores h4 {margin: 10px 0 6px;}
.factor {display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr) 3.2em; gap: 8px; align-items: center;
         margin: 4px 0; font-size: .92em;}
.fbarra {height: 9px; border-radius: 4px; background: var(--border-color-primary); overflow: hidden;}
.fbarra .neg {height: 100%; background: #c0392b;} .fbarra .pos {height: 100%; background: #2e8b57;}
.fvalor {text-align: right; font-variant-numeric: tabular-nums;}
.nota {font-size: .85em; opacity: .75;}
"""

AVISO = ("<div class='aviso'><b>Prototipo académico.</b> El modelo se entrenó con una encuesta <b>simulada</b>, "
         "calibrada con estudios publicados; no se ha validado con estudiantes reales y no debe usarse para decidir "
         "sobre personas reales. La página no guarda lo que ingresas, y los archivos que subas se borran "
         "automáticamente del servidor en menos de dos horas.</div>")

COMO_FUNCIONA = f"""
### Qué hace
En la semana 4 del primer ciclo, el sistema estima la **probabilidad de que cada ingresante desapruebe** el ciclo
(promedio menor que {NOTA_APROBATORIA}) a partir de la encuesta de ingreso, los datos de admisión y la asistencia de
las primeras cuatro semanas. Ordena a la cohorte de mayor a menor riesgo y reparte los cupos de tutoría:

| Nivel | Parte de la cohorte | Acción |
|---|---|---|
| 3 | 10 % con mayor riesgo | {ACCION[3]} |
| 2 | siguiente 10 % | {ACCION[2]} |
| 1 | siguiente 20 % | {ACCION[1]} |
| 0 | resto | {ACCION[0]} |

Los niveles 3 y 2, el 20 % de la cohorte, reciben tutoría. Además, unas reglas simples detectan necesidades concretas
(académica, vocacional, económica, de adaptación o emocional) y sugieren a qué servicio derivar. **La decisión final
siempre es del equipo de tutoría.**

### El modelo
- Regresión **Elastic Net** que predice el promedio del primer ciclo. La probabilidad de desaprobar sale de comparar esa
  predicción con los errores que el modelo cometió en validación cruzada (fuera de pliegue).
- En la cohorte de evaluación simulada, el 20 % priorizado contiene al **50.5 %** de quienes desaprueban, frente al
  37.0 % de ordenar solo por el promedio de secundaria y al 40.1 % de un modelo sin la encuesta.
- El análisis de sensibilidad (anexo 13.8 del informe) muestra que, si la realidad es menos predecible que la
  simulación, esa cifra baja a entre 36 % y 39 %. Antes de usarlo con estudiantes reales hay que validarlo con la
  encuesta piloto.

### Lo que no hace esta demo
El servicio cognitivo de la sección 9.6 (análisis de la pregunta abierta) no se incluye, porque necesita descargar un
modelo de lenguaje.

Versión del modelo: {SISTEMA.get('version', '1.0')} · entrenado el {SISTEMA.get('fecha_entrenamiento', '—')}
con scikit-learn {SISTEMA.get('version_sklearn', '—')}.
"""

# ---------------------------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------------------------
with gr.Blocks(title="Priorización de ingresantes", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# Priorización temprana de ingresantes en riesgo académico\n"
                "Ingresa los datos de un estudiante en la semana 4 del primer ciclo y el sistema estima su riesgo de "
                "desaprobar y si necesita tutoría.")
    gr.HTML(AVISO)

    with gr.Tab("Un estudiante"):
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    b_bajo = gr.Button("Ejemplo: riesgo bajo", size="sm")
                    b_medio = gr.Button("Ejemplo: riesgo medio", size="sm")
                    b_alto = gr.Button("Ejemplo: riesgo alto", size="sm")
                with gr.Accordion("1. Datos generales", open=True):
                    with gr.Row():
                        edad = gr.Number(label="Edad", value=18, minimum=16, maximum=60, precision=0)
                        sexo = gr.Radio(["Femenino", "Masculino"], label="Sexo", value="Femenino")
                    with gr.Row():
                        procedencia = gr.Dropdown(PROCEDENCIAS, label="Lugar de procedencia", value="Trujillo")
                        facultad = gr.Dropdown(FACULTADES, label="Facultad", value="Ingeniería")
                with gr.Accordion("2. Familia, economía y traslado", open=True):
                    with gr.Row():
                        nse = gr.Dropdown(NSE, label="Nivel socioeconómico", value="C", info="A es el más alto; E, el más bajo")
                        financiamiento = gr.Dropdown(FINANCIAMIENTO, label="¿Cómo financia sus estudios?", value="Solo familia")
                    with gr.Row():
                        vive_con = gr.Dropdown(VIVE_CON, label="¿Con quién vive?", value="Familia")
                        convivientes = gr.Number(label="¿Con cuántas personas vive?", value=4, minimum=0, maximum=15, precision=0)
                    with gr.Row():
                        primera_gen = gr.Checkbox(label="Es la primera generación de su familia en la universidad")
                        pareja = gr.Checkbox(label="Tiene pareja")
                        hijos = gr.Checkbox(label="Tiene hijos")
                    horas_trabajo = gr.Slider(0, 60, value=0, step=1, label="Horas de trabajo por semana")
                    traslado = gr.Slider(5, 120, value=30, step=5, label="Minutos de traslado a la universidad")
                    with gr.Row():
                        transporte = gr.Checkbox(label="Tiene transporte propio")
                        internet = gr.Checkbox(label="Tiene internet en casa", value=True)
                with gr.Accordion("3. Estudios y bienestar", open=True):
                    with gr.Row():
                        secundaria = gr.Number(label="Promedio de secundaria (0 a 20)", value=14.5, minimum=0, maximum=20)
                        admision = gr.Number(label="Nota del examen de admisión (0 a 20)", value=13.0, minimum=0, maximum=20)
                    sesiones = gr.Slider(0, SESIONES_4SEM, value=15, step=1,
                                         label=f"Clases a las que asistió en las primeras 4 semanas (de {SESIONES_4SEM})")
                    convencimiento = gr.Slider(1, 5, value=4, step=1, label="¿Qué tan convencido está de su carrera? (1 a 5)")
                    estudio = gr.Slider(0, 70, value=15, step=1, label="Horas de estudio por semana, fuera de clase")
                    sueno = gr.Slider(3, 12, value=7, step=0.5, label="Horas de sueño por noche")
                    felicidad = gr.Slider(1, 10, value=7, step=1, label="Nivel de felicidad (1 a 10)")
                boton = gr.Button("Evaluar", variant="primary", size="lg")
            with gr.Column(scale=2):
                tarjeta = gr.HTML("<p class='nota'>Completa los datos y pulsa <b>Evaluar</b>.</p>")
                mensaje = gr.Markdown()
                with gr.Accordion("¿Por qué este resultado?", open=True):
                    factores = gr.HTML()

        entradas = [edad, sexo, procedencia, facultad, nse, primera_gen, financiamiento, vive_con, convivientes, pareja,
                    hijos, horas_trabajo, transporte, traslado, internet, secundaria, admision, convencimiento, estudio,
                    sueno, felicidad, sesiones]
        salidas = [tarjeta, mensaje, factores]
        boton.click(evaluar_estudiante, entradas, salidas)
        for b, clave in [(b_bajo, "bajo"), (b_medio, "medio"), (b_alto, "alto")]:
            b.click(lambda c=clave: EJEMPLOS[c], None, entradas).then(evaluar_estudiante, entradas, salidas)

    with gr.Tab("Una cohorte (CSV)"):
        gr.Markdown("Sube la tabla de la semana 4 con **una fila por estudiante** y las mismas columnas que la plantilla "
                    "(una columna `id` es opcional). El sistema ordena a toda la cohorte y reparte los cupos de tutoría.")
        with gr.Row():
            archivo = gr.File(label="Archivo CSV", file_types=[".csv"], type="filepath")
            with gr.Column():
                b_ejemplo = gr.Button("Usar la cohorte de ejemplo (1 500 ingresantes simulados)")
                gr.DownloadButton("Descargar la plantilla (la misma cohorte de ejemplo)", value=str(EJEMPLO_COHORTE))
                b_cohorte = gr.Button("Priorizar la cohorte", variant="primary")
        resumen = gr.Markdown()
        tabla = gr.Dataframe(label="Cola de prioridad", interactive=False, max_height=480, wrap=True,
                             column_widths=["8%", "7%", "11%", "7%", "17%", "38%", "12%"])
        descarga = gr.DownloadButton("Descargar resultados (CSV)", visible=False)
        b_ejemplo.click(lambda: str(EJEMPLO_COHORTE), None, archivo).then(evaluar_cohorte, archivo, [resumen, tabla, descarga])
        b_cohorte.click(evaluar_cohorte, archivo, [resumen, tabla, descarga])

    with gr.Tab("Cómo funciona"):
        gr.Markdown(COMO_FUNCIONA)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue"), css=CSS)
