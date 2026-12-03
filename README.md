# Sistema de priorización temprana de ingresantes en riesgo académico

Proyecto del curso de Machine Learning · Universidad Privada Antenor Orrego.

En la semana 4 del primer ciclo, el sistema estima la **probabilidad de que cada ingresante desapruebe el ciclo**
a partir de una encuesta de ingreso, los datos de admisión y la asistencia de las primeras cuatro semanas.
Después ordena a la cohorte por riesgo y reparte los cupos de tutoría: el 10 % con más riesgo recibe prioridad
alta, el siguiente 10 % prioridad media y el siguiente 20 % queda en vigilancia.

> **Prototipo académico.** El modelo se entrenó con una encuesta **simulada**, calibrada con estudios publicados.
> No se ha validado con estudiantes reales y no debe usarse para tomar decisiones sobre personas reales.

## Probar en línea

**https://edwbryan.github.io/desempeno-academico/**

No hay que instalar nada: llenas el formulario y la página responde si el estudiante necesita tutoría, con qué
prioridad, a qué servicios derivarlo y por qué. También prioriza una cohorte completa desde un archivo CSV.
El cálculo se hace en tu navegador, así que los datos no se envían a ningún servidor.

![Interfaz web](docs/interfaz.png)

## Resultados principales (cohorte de evaluación simulada, 1 500 ingresantes)

| Cómo se eligen los 300 cupos (20 %) | Desaprobados alcanzados (de 192) | Captura |
|---|---|---|
| Al azar | ≈ 38 | 20 % |
| Promedio de secundaria (regla simple) | ≈ 71 | 37.0 % |
| Modelo sin la encuesta | ≈ 77 | 40.1 % |
| **Este sistema (Elastic Net)** | **97** | **50.5 %** |

El análisis de sensibilidad (anexo 13.8 del informe) muestra que, si la realidad es menos predecible que la
simulación, la captura baja a entre 36 % y 39 %.

## 1. La página en línea y cómo se verificó

La página (`index.html`) repite en JavaScript el cálculo del modelo guardado. Como el modelo es lineal, basta con
exportar los parámetros del preprocesamiento, los coeficientes y los errores de referencia a `web/modelo_datos.js`;
`web/modelo.js` hace las mismas cuentas que `despliegue/servicio/`. Con los 1 500 estudiantes de la cohorte de
evaluación da **exactamente** las mismas probabilidades y niveles que el notebook:

```bash
node web/verificar.js
```

Si se vuelve a entrenar el modelo, hay que exportarlo de nuevo con `python web/exportar_modelo.py` y repetir la
verificación. Para abrir la página en tu computadora sin internet:
`python -m http.server` en la carpeta del repositorio y luego http://127.0.0.1:8000.

## 2. Usar la interfaz en Python (Gradio)

La misma interfaz existe en Python (`app.py`), con las funciones del servicio. Necesitas Python 3.11 o más reciente.

```bash
git clone https://github.com/EdwBryan/desempeno-academico.git
cd desempeno-academico
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre http://127.0.0.1:7860 en el navegador. Si no usas Git, descarga el repositorio con **Code → Download ZIP**,
descomprímelo y ejecuta los mismos comandos desde el `pip install`.

La interfaz tiene tres pestañas:

- **Un estudiante:** formulario con las respuestas de la encuesta. Devuelve si necesita tutoría, su nivel (0 a 3),
  la probabilidad de desaprobar, su puesto en la cola, la ficha para el tutor con las derivaciones y las respuestas
  que más influyen en el resultado (valores SHAP).
- **Una cohorte (CSV):** sube la tabla de la semana 4 y devuelve la cola de prioridad completa, que se puede
  descargar. El botón «Usar la cohorte de ejemplo» carga los 1 500 ingresantes simulados de la evaluación.
- **Cómo funciona:** explicación del modelo y sus límites.

## 3. Usar la API (FastAPI)

```bash
cd despliegue
pip install -r requirements.txt
uvicorn servicio.app:app --reload
```

La documentación interactiva queda en http://127.0.0.1:8000/docs. Puntos de acceso:

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/salud` | Estado del servicio, versión y fecha del modelo |
| POST | `/estudiante` | Evalúa a un estudiante; su puesto se estima frente a la cohorte de desarrollo |
| POST | `/priorizar` | Evalúa una cohorte completa y reparte los niveles por cupos |

## 4. Ejecutar las pruebas

```bash
cd despliegue
pytest
```

Son 10 pruebas (sección 9.5 del informe): equivalencia exacta con el notebook, cumplimiento de los cupos,
faltantes, valores imposibles, entradas inválidas, bandera de cuidado, cohortes pequeñas, latencia y procedencias
desconocidas.

## 5. Reproducir el entrenamiento

Abre `desempeno_academico_v8.ipynb` en Google Colab y ejecuta todas las celdas. El notebook genera la encuesta
simulada (`encuesta_desempeno_academico.csv`), entrena y evalúa los modelos, guarda el sistema
(`sistema_priorizacion.joblib`) y escribe la carpeta `despliegue/`. Con la semilla 42 y las versiones de
`despliegue/requirements.txt`, las cifras se reproducen. El anexo 13.8, al final, tarda unos 12 minutos más y se
puede omitir.

## Estructura del repositorio

```
desempeno-academico/
├── README.md                          Este archivo
├── index.html                         Página en línea (GitHub Pages)
├── web/                               modelo.js, modelo_datos.js, exportar_modelo.py, verificar.js
├── app.py                             Interfaz en Python (Gradio)
├── requirements.txt                   Paquetes de la interfaz en Python
├── desempeno_academico_v8.ipynb       Notebook completo, con el anexo 13.8
├── encuesta_desempeno_academico.csv   Encuesta simulada (la genera la sección 3.2)
├── sistema_priorizacion.joblib        Modelo, errores de referencia y capacidad (secciones 6.5 y 9.3)
├── docs/interfaz.png                  Captura de la interfaz
├── informe/                           Informe técnico en Word
└── despliegue/                        Lo genera el notebook en la sección 9
    ├── requirements.txt
    ├── cohorte_eval_cruda.csv         Cohorte de evaluación sin limpiar (para las pruebas)
    ├── referencia_eval.csv            Probabilidades y niveles del notebook (para las pruebas)
    ├── servicio/                      app.py (API), nucleo.py, esquemas.py, preparacion.py, reglas.py
    └── tests/test_servicio.py         10 pruebas
```

La interfaz en Python (`app.py`) no repite la lógica del modelo: importa las mismas funciones de
`despliegue/servicio/` que usan la API y el notebook. La página en línea sí la repite en JavaScript, y
`web/verificar.js` comprueba que coincida.

## Formato del CSV de una cohorte

Una fila por estudiante con estas 23 columnas (más una columna `id` opcional). La plantilla es
`despliegue/cohorte_eval_cruda.csv`.

| Columna | Valores |
|---|---|
| `edad` | años |
| `sexo` | Femenino, Masculino |
| `lugar_procedencia` | Trujillo, Otra provincia de La Libertad, Cajamarca, Lambayeque, Áncash, Piura, Lima, Otro departamento |
| `facultad` | Ingeniería, Ciencias de la Salud, Ciencias Económicas, Derecho y Ciencias Políticas, Educación y Humanidades, Arquitectura y Urbanismo |
| `nivel_socioeconomico` | A, B, C, D, E |
| `primera_generacion`, `tiene_pareja`, `tiene_hijos`, `transporte_propio`, `acceso_internet` | 1 = sí, 0 = no |
| `financiamiento` | Solo familia, Familia y trabajo, Beca, Crédito u otro |
| `vive_con` | Familia, Solo, Compañeros, Pareja |
| `num_convivientes` | número de personas |
| `situacion_laboral` | No trabaja, Medio tiempo, Tiempo completo |
| `horas_trabajo_sem`, `horas_estudio_sem` | horas por semana |
| `tiempo_traslado_min` | minutos |
| `promedio_secundaria`, `nota_admision` | escala de 0 a 20 |
| `convencimiento_carrera` | 1 a 5 |
| `horas_sueno` | horas por noche |
| `nivel_felicidad` | 1 a 10 |
| `asistencia_4sem_pct` | porcentaje de clases asistidas en las primeras 4 semanas |

Las celdas vacías se aceptan: el sistema las imputa como en el notebook y la ficha pide verificar ese dato en la
entrevista.

## Ética y privacidad

- La decisión final siempre es del equipo de tutoría; el sistema solo ordena y sugiere.
- La página en línea hace el cálculo en el navegador: los datos y los archivos que se abren no se envían a ningún
  servidor. La interfaz en Python no guarda los datos, y los archivos subidos se borran en menos de dos horas.
- Con datos reales, el tratamiento debe cumplir la Ley N.° 29733 de Protección de Datos Personales y su reglamento
  (sección 11 del informe).

## Autores

Estudiantes del curso de Machine Learning, Universidad Privada Antenor Orrego (ver la portada del informe).
