// Comprueba que la versión en JavaScript da los mismos resultados que el notebook en la cohorte de evaluación.
// Ejecutar desde la raíz del repositorio:  node web/verificar.js
const fs = require("fs");
const path = require("path");

const raiz = path.resolve(__dirname, "..");
globalThis.window = globalThis;
require(path.join(raiz, "web", "modelo_datos.js"));
const P = require(path.join(raiz, "web", "modelo.js"));

const sistema = P.crearSistema(globalThis.MODELO_DATOS);
const cohorte = P.leerCSV(fs.readFileSync(path.join(raiz, "despliegue", "cohorte_eval_cruda.csv"), "utf8"));
const referencia = P.leerCSV(fs.readFileSync(path.join(raiz, "despliegue", "referencia_eval.csv"), "utf8"));

const t0 = Date.now();
const resultados = sistema.cohorte(cohorte.filas);
const ms = Date.now() - t0;

let difMax = 0, nivelesDistintos = 0;
const porId = new Map(cohorte.filas.map((f, i) => [f.id, resultados[i]]));
for (const r of referencia.filas) {
  const js = porId.get(r.id);
  difMax = Math.max(difMax, Math.abs(js.prob - Number(r.prob_eval)));
  if (js.ficha.nivel !== Number(r.nivel_eval)) nivelesDistintos++;
}
const conteo = [3, 2, 1, 0].map((k) => resultados.filter((r) => r.ficha.nivel === k).length);
console.log(`${resultados.length} estudiantes en ${ms} ms | niveles 3/2/1/0: ${conteo.join(" / ")}`);
console.log(`Diferencia máxima de probabilidad frente al notebook: ${difMax.toExponential(1)} | niveles distintos: ${nivelesDistintos}`);
if (referencia.filas.length !== resultados.length || difMax > 1e-12 || nivelesDistintos > 0) {
  console.error("ERROR: la versión en JavaScript no coincide con el notebook");
  process.exit(1);
}
console.log("OK: la versión en JavaScript coincide con el notebook");
