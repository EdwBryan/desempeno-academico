/*
 * Núcleo del sistema de priorización en JavaScript, sin dependencias.
 *
 * Repite paso a paso el código de Python del servicio (despliegue/servicio: preparacion.py, nucleo.py y
 * reglas.py) y la explicación SHAP de app.py. Los parámetros del modelo están en web/modelo_datos.js, que
 * genera web/exportar_modelo.py a partir de sistema_priorizacion.joblib. La comprobación de que da los
 * mismos resultados que Python está en web/verificar.js.
 */
(function (raiz) {
  "use strict";

  // ---------------------------------------------------------------- preparacion.py
  const PROCEDENCIAS = ["Trujillo", "Otra provincia de La Libertad", "Cajamarca", "Lambayeque",
    "Áncash", "Piura", "Lima", "Otro departamento"];
  const CANONICAS = Object.fromEntries(PROCEDENCIAS.map((p) => [p.toUpperCase(), p]));
  const NUMERICAS = ["edad", "num_convivientes", "tiene_pareja", "tiene_hijos", "horas_trabajo_sem", "transporte_propio",
    "tiempo_traslado_min", "acceso_internet", "primera_generacion", "promedio_secundaria", "nota_admision",
    "convencimiento_carrera", "horas_estudio_sem", "horas_sueno", "nivel_felicidad", "asistencia_4sem_pct"];
  const TEXTO = ["sexo", "lugar_procedencia", "facultad", "nivel_socioeconomico", "financiamiento", "vive_con", "situacion_laboral"];
  const VARIABLES = NUMERICAS.concat(TEXTO);

  const esFaltante = (v) => v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));

  function aNumero(v) {
    if (v === null || v === undefined) return NaN;
    if (typeof v === "number") return v;
    if (typeof v === "boolean") return v ? 1 : 0;
    const s = String(v).trim();
    if (s === "") return NaN;
    const n = Number(/^-?\d+,\d+$/.test(s) ? s.replace(",", ".") : s);  // acepta coma decimal (Excel en español)
    return Number.isNaN(n) ? NaN : n;
  }

  function aTexto(v) {
    if (v === null || v === undefined) return null;
    if (typeof v === "number" && Number.isNaN(v)) return null;
    const s = String(v);
    return s === "" ? null : s;
  }

  function corregirContradicciones(d) {
    if (d.vive_con === "Pareja" && d.tiene_pareja === 0) d.tiene_pareja = 1;   // vivir con la pareja implica tenerla
    const h = d.horas_trabajo_sem;
    if (!Number.isNaN(h)) {                                                    // las horas son el dato más preciso
      const segunHoras = h === 0 ? "No trabaja" : (h < 30 ? "Medio tiempo" : "Tiempo completo");
      if (d.situacion_laboral !== segunHoras) d.situacion_laboral = segunHoras;
    }
    if (d.vive_con === "Solo" && d.num_convivientes > 0) d.num_convivientes = 0;  // vivir solo implica 0 convivientes
  }

  function limpiar(d) {
    d.lugar_procedencia = d.lugar_procedencia === null ? null : (CANONICAS[d.lugar_procedencia.trim().toUpperCase()] ?? null);
    if (!(d.edad >= 16 && d.edad <= 60)) d.edad = NaN;
    if (d.horas_estudio_sem > 70) d.horas_estudio_sem = NaN;
    corregirContradicciones(d);
  }

  function agregarCaracteristicas(d) {
    // Una procedencia desconocida se toma como local: la mayoría de ingresantes es de Trujillo
    d.es_foraneo = d.lugar_procedencia !== null && d.lugar_procedencia !== "Trujillo" ? 1 : 0;
    d.foraneo_vive_solo = d.es_foraneo * (d.vive_con === "Solo" ? 1 : 0);
    d.carga_semanal = d.horas_trabajo_sem + d.horas_estudio_sem;
    d.ratio_estudio_trabajo = d.horas_estudio_sem / (d.horas_trabajo_sem + 1);
    d.log_horas_estudio = Math.log1p(d.horas_estudio_sem);
    d.desvio_sueno = Math.abs(d.horas_sueno - 7.5);
    d.exceso_trabajo = Number.isNaN(d.horas_trabajo_sem) ? NaN : Math.max(d.horas_trabajo_sem - 20, 0);
  }

  /** Convierte una fila (objeto con las 23 respuestas) como lo hace preparar() en Python. */
  function preparar(entrada) {
    const d = {};
    for (const c of NUMERICAS) d[c] = aNumero(entrada[c]);
    for (const c of TEXTO) d[c] = aTexto(entrada[c]);
    limpiar(d);
    agregarCaracteristicas(d);
    return d;
  }

  // ---------------------------------------------------------------- modelo (Pipeline de scikit-learn)
  function crearModelo(M) {
    const B = M.bloques;
    const residuosOrdenados = M.residuos.slice().sort((a, b) => a - b);

    function transformar(d) {
      const z = [];
      B.num.columnas.forEach((c, i) => {
        const v = Number.isNaN(d[c]) ? B.num.mediana[i] : d[c];
        z.push((v - B.num.media[i]) / B.num.escala[i]);
      });
      B.bin.columnas.forEach((c, i) => z.push(Number.isNaN(d[c]) ? B.bin.moda[i] : d[c]));
      B.ord.columnas.forEach((c, i) => {
        const v = d[c] === null ? B.ord.moda[i] : d[c];
        const k = B.ord.categorias[i].indexOf(v);
        if (k < 0) throw new Error(`Valor no reconocido en ${c}: «${v}». Valores válidos: ${B.ord.categorias[i].join(", ")}.`);
        z.push((k - B.ord.media[i]) / B.ord.escala[i]);
      });
      B.nom.columnas.forEach((c, i) => {
        const v = d[c] === null ? B.nom.moda[i] : d[c];
        B.nom.categorias[i].forEach((cat, k) => {
          if (k !== B.nom.descartada[i]) z.push(v === cat ? 1 : 0);   // categoría desconocida: todo en 0
        });
      });
      return z;
    }

    function predecir(z) {
      let s = 0;
      for (let i = 0; i < z.length; i++) s += M.coeficientes[i] * z[i];
      return s + M.intercepto;
    }

    function probDesaprobar(pred) {
      let n = 0;
      for (const r of M.residuos) if (pred + r < M.nota_aprobatoria) n++;
      return n / M.residuos.length;
    }

    /** Puntos de nota que suma o resta cada variable de la encuesta frente al promedio de la cohorte de desarrollo. */
    function contribuciones(z) {
      const porVariable = {};
      z.forEach((v, i) => {
        const nombre = M.variable_de_salida[i];
        porVariable[nombre] = (porVariable[nombre] ?? 0) + M.coeficientes[i] * (v - M.media_referencia[i]);
      });
      return porVariable;
    }

    /** Intervalo en el que cae la nota en 8 de cada 10 casos (cuantiles 10 y 90 de predicción + errores). */
    function intervalo(pred) {
      const valores = residuosOrdenados.map((r) => pred + r);
      return [cuantil(valores, 0.1, true), cuantil(valores, 0.9, true)];
    }

    return { transformar, predecir, probDesaprobar, contribuciones, intervalo };
  }

  // ---------------------------------------------------------------- nucleo.py
  /** np.quantile con el método lineal (incluido su redondeo cuando la fracción es 0.5 o más). */
  function cuantil(valores, q, yaOrdenados = false) {
    const a = yaOrdenados ? valores : valores.slice().sort((x, y) => x - y);
    const posicion = (a.length - 1) * q;
    const anterior = Math.floor(posicion);
    const siguiente = Math.min(anterior + 1, a.length - 1);
    const t = posicion - anterior;
    const dif = a[siguiente] - a[anterior];
    return t >= 0.5 ? a[siguiente] - dif * (1 - t) : a[anterior] + dif * t;
  }

  function calcularCortes(prob, capacidad) {
    const ordenadas = prob.slice().sort((x, y) => x - y);
    let acumulado = 0;
    const cortes = {};
    for (const nivel of [3, 2, 1]) {
      acumulado += capacidad[nivel];
      cortes[nivel] = cuantil(ordenadas, 1 - acumulado, true);
    }
    return cortes;
  }

  const asignarNivel = (p, cortes) => (p >= cortes[3] ? 3 : p >= cortes[2] ? 2 : p >= cortes[1] ? 1 : 0);

  // ---------------------------------------------------------------- reglas.py
  const ACCION = {
    3: "Prioridad alta: entrevista individual con tutor en la semana 5 y plan de acompañamiento",
    2: "Prioridad media: tutoría grupal y seguimiento quincenal",
    1: "Vigilancia: mensaje de contacto y revisión tras la primera evaluación parcial",
    0: "Sin acción académica: se informa de los servicios disponibles",
  };

  // Formatos de Python: {:.0f} redondea los empates al par; {:g} usa 6 cifras significativas
  function f0(x) {
    const piso = Math.floor(x);
    if (x - piso === 0.5) return String(piso % 2 === 0 ? piso : piso + 1);
    return x.toFixed(0);
  }
  const fg = (x) => String(Number(x.toPrecision(6)));

  const REGLAS = {
    "Académica": {
      servicio: "Tutoría académica y reforzamiento",
      columnas: ["asistencia_4sem_pct", "horas_estudio_sem"],
      condicion: (d) => d.asistencia_4sem_pct < 80 || d.horas_estudio_sem < 6,
      detalle: (d) => [[d.asistencia_4sem_pct < 80, () => `asistió al ${f0(d.asistencia_4sem_pct)} % de las sesiones`],
                       [d.horas_estudio_sem < 6, () => `estudia ${f0(d.horas_estudio_sem)} h por semana`]],
    },
    "Vocacional": {
      servicio: "Orientación vocacional",
      columnas: ["convencimiento_carrera"],
      condicion: (d) => d.convencimiento_carrera <= 2,
      detalle: (d) => [[true, () => `convencimiento con la carrera de ${f0(d.convencimiento_carrera)} sobre 5`]],
    },
    "Económica-laboral": {
      servicio: "Bienestar: becas y apoyo económico",
      columnas: ["horas_trabajo_sem", "financiamiento", "acceso_internet", "nivel_socioeconomico"],
      condicion: (d) => d.horas_trabajo_sem >= 20 || d.financiamiento === "Crédito u otro"
        || (d.acceso_internet === 0 && ["D", "E"].includes(d.nivel_socioeconomico)),
      detalle: (d) => [[d.horas_trabajo_sem >= 20, () => `trabaja ${f0(d.horas_trabajo_sem)} h por semana`],
                       [d.financiamiento === "Crédito u otro", () => "depende de un crédito"],
                       [d.acceso_internet === 0 && ["D", "E"].includes(d.nivel_socioeconomico),
                        () => `sin internet en casa (NSE ${d.nivel_socioeconomico})`]],
    },
    "Adaptación y conciliación": {
      servicio: "Consejería de adaptación y tutoría de pares",
      columnas: ["foraneo_vive_solo", "tiempo_traslado_min", "tiene_hijos"],
      condicion: (d) => d.foraneo_vive_solo === 1 || d.tiempo_traslado_min >= 60 || d.tiene_hijos === 1,
      detalle: (d) => [[d.foraneo_vive_solo === 1, () => "foráneo que vive solo"],
                       [d.tiempo_traslado_min >= 60, () => `tarda ${f0(d.tiempo_traslado_min)} min en llegar`],
                       [d.tiene_hijos === 1, () => "tiene hijos"]],
    },
    "Bienestar emocional": {
      servicio: "Psicopedagogía y bienestar",
      columnas: ["nivel_felicidad", "horas_sueno"],
      condicion: (d) => d.nivel_felicidad <= 4 || d.horas_sueno <= 5,
      detalle: (d) => [[d.nivel_felicidad <= 4, () => `felicidad de ${f0(d.nivel_felicidad)} sobre 10`],
                       [d.horas_sueno <= 5, () => `duerme ${fg(d.horas_sueno)} h`]],
    },
  };
  const detalleDe = (n, d) => REGLAS[n].detalle(d).filter(([c]) => c).map(([, texto]) => texto());
  const PSICO = REGLAS["Bienestar emocional"].servicio;

  /** Ficha para el tutor de un estudiante, igual que ficha() en reglas.py. */
  function ficha(d, prob, nivel, puesto, total) {
    const lista = Object.keys(REGLAS).filter((n) => REGLAS[n].condicion(d));
    const servicios = lista.map((n) => REGLAS[n].servicio);
    const sinDato = Object.keys(REGLAS).filter((n) => !lista.includes(n) && REGLAS[n].columnas.some((c) => esFaltante(d[c])));
    const bandera = d.nivel_felicidad <= 3;
    let deriva, modo;
    if (nivel >= 2) {
      deriva = servicios.length ? servicios : ["Tutoría académica (sin necesidad declarada: explorar en la entrevista)"];
      modo = "Derivar a";
    } else if (nivel === 1) {
      deriva = servicios; modo = "Informar de";
    } else {
      deriva = []; modo = "";
    }
    if (bandera && !(modo === "Derivar a" && deriva.includes(PSICO))) {
      deriva = [PSICO + " (bandera de cuidado)"].concat(deriva.filter((s) => s !== PSICO));
      modo = nivel === 0 ? "Derivar a" : modo;
    }
    const partes = [`Puesto ${puesto} de ${total} · Nivel ${nivel} · ${f0(100 * prob)} % de probabilidad de desaprobar.`,
      `${ACCION[nivel]}.`];
    if (lista.length) partes.push("Necesidades: " + lista.map((n) => `${n} (${detalleDe(n, d).join(", ")})`).join("; ") + ".");
    if (deriva.length && modo) partes.push(`${modo}: ` + deriva.join(", ") + ".");
    if (sinDato.length) partes.push("Verificar en la entrevista (faltan datos): " + sinDato.join(", ") + ".");
    partes.push("La decisión final corresponde al equipo de tutoría o bienestar.");
    return { puesto, prob_desaprobar: Math.round(prob * 1000) / 1000, nivel, necesidades: lista, modo: modo || "Ninguna",
      servicios: deriva, bandera_cuidado: bandera, sin_dato: sinDato, mensaje: partes.join("\n") };
  }

  // ---------------------------------------------------------------- servicio (app.py de la API)
  function crearSistema(M) {
    const modelo = crearModelo(M);
    const capacidad = { 3: M.capacidad["3"], 2: M.capacidad["2"], 1: M.capacidad["1"] };
    const cortesReferencia = calcularCortes(M.prob_referencia, capacidad);

    function evaluar(entrada) {
      const d = preparar(entrada);
      const z = modelo.transformar(d);
      const pred = modelo.predecir(z);
      return { d, z, pred, prob: modelo.probDesaprobar(pred) };
    }

    /** Un estudiante: su puesto y nivel se estiman frente a la cohorte de desarrollo (POST /estudiante). */
    function estudiante(entrada) {
      const e = evaluar(entrada);
      const ref = M.prob_referencia;
      const puesto = ref.reduce((n, p) => n + (p > e.prob ? 1 : 0), 0) + 1;
      const nivel = asignarNivel(e.prob, cortesReferencia);
      return { ...e, ficha: ficha(e.d, e.prob, nivel, puesto, ref.length), intervalo: modelo.intervalo(e.pred),
        contribuciones: modelo.contribuciones(e.z) };
    }

    /** Una cohorte: la cola y los niveles se calculan sobre la misma cohorte (POST /priorizar). */
    function cohorte(filas) {
      const evaluados = filas.map((f, i) => {
        try { return evaluar(f); } catch (err) { throw new Error(`Fila ${i + 1}: ${err.message}`); }
      });
      const prob = evaluados.map((e) => e.prob);
      const cortes = calcularCortes(prob, capacidad);
      const ordenadas = prob.slice().sort((a, b) => b - a);
      return evaluados.map((e) => {
        let mayores = 0;
        while (mayores < ordenadas.length && ordenadas[mayores] > e.prob) mayores++;
        return { ...e, ficha: ficha(e.d, e.prob, asignarNivel(e.prob, cortes), mayores + 1, prob.length) };
      });
    }

    return { estudiante, cohorte, datos: M };
  }

  // ---------------------------------------------------------------- CSV
  /** Lee un CSV (coma o punto y coma, con comillas) y devuelve una lista de objetos por fila. */
  function leerCSV(texto) {
    texto = texto.replace(/^﻿/, "");
    const primera = texto.split(/\r?\n/, 1)[0];
    const sep = (primera.match(/;/g) || []).length > (primera.match(/,/g) || []).length ? ";" : ",";
    const filas = [];
    let fila = [], campo = "", comillas = false;
    for (let i = 0; i < texto.length; i++) {
      const ch = texto[i];
      if (comillas) {
        if (ch === '"' && texto[i + 1] === '"') { campo += '"'; i++; }
        else if (ch === '"') comillas = false;
        else campo += ch;
      } else if (ch === '"') comillas = true;
      else if (ch === sep) { fila.push(campo); campo = ""; }
      else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && texto[i + 1] === "\n") i++;
        fila.push(campo); campo = "";
        if (fila.some((x) => x !== "")) filas.push(fila);
        fila = [];
      } else campo += ch;
    }
    fila.push(campo);
    if (fila.some((x) => x !== "")) filas.push(fila);
    if (!filas.length) return { columnas: [], filas: [] };
    const columnas = filas[0].map((c) => c.trim());
    return { columnas, filas: filas.slice(1).map((f) => Object.fromEntries(columnas.map((c, j) => [c, f[j] ?? ""]))) };
  }

  const API = { PROCEDENCIAS, VARIABLES, NUMERICAS, TEXTO, ACCION, REGLAS, preparar, cuantil, calcularCortes,
    asignarNivel, ficha, crearSistema, leerCSV, f0, detalle: detalleDe };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else raiz.Priorizacion = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
