#!/usr/bin/env python3
"""
Scoring de riesgo crediticio con regresion logistica (implementada desde cero).
Autor: Gisela Yamilet Cruz Herrera
Lee data/creditos.csv, entrena el modelo, lo evalua en datos de prueba y
guarda los resultados en outputs/. Solo usa la biblioteca estandar de Python;
matplotlib es opcional y solo se usa para la grafica ROC.
"""
import csv, json, math, random
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "creditos.csv"
OUT = BASE / "outputs"
VARIABLES = ["edad", "ingreso_mensual", "antiguedad_laboral_meses",
             "razon_deuda_ingreso", "atrasos_previos", "monto_solicitado"]

def cargar_datos():
    with open(DATA, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    X = [[float(f[v]) for v in VARIABLES] for f in filas]
    y = [int(f["incumplimiento"]) for f in filas]
    return X, y

def dividir(X, y, semilla=42, prop_prueba=0.25):
    """Division estratificada: conserva la proporcion de incumplimientos."""
    rng = random.Random(semilla)
    idx_pos = [i for i, v in enumerate(y) if v == 1]
    idx_neg = [i for i, v in enumerate(y) if v == 0]
    rng.shuffle(idx_pos); rng.shuffle(idx_neg)
    n_pos, n_neg = int(len(idx_pos)*prop_prueba), int(len(idx_neg)*prop_prueba)
    prueba = idx_pos[:n_pos] + idx_neg[:n_neg]
    entrena = idx_pos[n_pos:] + idx_neg[n_neg:]
    return entrena, prueba

def estandarizar(X_ent, X_pru):
    medias, desv = [], []
    for j in range(len(VARIABLES)):
        col = [f[j] for f in X_ent]
        m = sum(col)/len(col)
        d = math.sqrt(sum((v-m)**2 for v in col)/len(col)) or 1.0
        medias.append(m); desv.append(d)
    norm = lambda X: [[(f[j]-medias[j])/desv[j] for j in range(len(VARIABLES))] for f in X]
    return norm(X_ent), norm(X_pru), medias, desv

def sigmoide(z):
    return 1/(1+math.exp(-max(-35, min(35, z))))

def entrenar(X, y, tasa=0.1, iteraciones=3000, penalizacion=0.001):
    """Descenso de gradiente sobre la log-verosimilitud con penalizacion L2."""
    w = [0.0]*len(VARIABLES); b = 0.0; n = len(y)
    for _ in range(iteraciones):
        grad_w = [0.0]*len(w); grad_b = 0.0
        for xi, yi in zip(X, y):
            error = sigmoide(sum(wj*xj for wj, xj in zip(w, xi)) + b) - yi
            for j in range(len(w)):
                grad_w[j] += error*xi[j]
            grad_b += error
        for j in range(len(w)):
            w[j] -= tasa*(grad_w[j]/n + penalizacion*w[j])
        b -= tasa*grad_b/n
    return w, b

def predecir(X, w, b):
    return [sigmoide(sum(wj*xj for wj, xj in zip(w, xi)) + b) for xi in X]

def auc(y, p):
    """Area bajo la curva ROC por el estadistico de rangos (Mann-Whitney)."""
    pares = sorted(zip(p, y))
    rangos, i = {}, 0
    while i < len(pares):
        j = i
        while j < len(pares) and pares[j][0] == pares[i][0]:
            j += 1
        for k in range(i, j):
            rangos[k] = (i+1+j)/2
        i = j
    suma_pos = sum(rangos[k] for k, (_, yi) in enumerate(pares) if yi == 1)
    n_pos, n_neg = sum(y), len(y)-sum(y)
    return (suma_pos - n_pos*(n_pos+1)/2) / (n_pos*n_neg)

def metricas(y, p, umbral=0.5):
    pred = [1 if v >= umbral else 0 for v in p]
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y, pred) if a == 0 and b == 0)
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    return {"exactitud": (tp+tn)/len(y), "precision": precision, "recall": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
            "auc": auc(y, p), "tp": tp, "fp": fp, "fn": fn, "tn": tn}

def grafica_roc(y, p):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    umbrales = sorted(set(p), reverse=True)
    tpr, fpr = [0.0], [0.0]
    P, N = sum(y), len(y)-sum(y)
    for u in umbrales:
        tpr.append(sum(1 for a, b in zip(y, p) if a == 1 and b >= u)/P)
        fpr.append(sum(1 for a, b in zip(y, p) if a == 0 and b >= u)/N)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="Modelo logistico")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    plt.xlabel("Tasa de falsos positivos"); plt.ylabel("Tasa de verdaderos positivos")
    plt.title("Curva ROC - Scoring de riesgo crediticio"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT/"curva_roc.png", dpi=150); plt.close()

def main():
    OUT.mkdir(exist_ok=True)
    X, y = cargar_datos()
    idx_ent, idx_pru = dividir(X, y)
    X_ent, X_pru, medias, desv = estandarizar([X[i] for i in idx_ent], [X[i] for i in idx_pru])
    y_ent = [y[i] for i in idx_ent]; y_pru = [y[i] for i in idx_pru]
    w, b = entrenar(X_ent, y_ent)
    # Umbral optimo: el que maximiza F1 en entrenamiento (nunca en prueba).
    p_ent = predecir(X_ent, w, b)
    umbral = max([i/100 for i in range(5, 96)],
                 key=lambda u: metricas(y_ent, p_ent, u)["f1"])
    p_pru = predecir(X_pru, w, b)
    m = metricas(y_pru, p_pru, umbral)
    coeficientes = {v: {"coeficiente": round(wj, 4), "odds_ratio": round(math.exp(wj), 4)}
                    for v, wj in zip(VARIABLES, w)}
    resultados = {"n_total": len(y), "n_entrenamiento": len(y_ent), "n_prueba": len(y_pru),
                  "tasa_incumplimiento": round(sum(y)/len(y), 4),
                  "intercepto": round(b, 4), "umbral_optimo": umbral, "coeficientes": coeficientes,
                  "metricas_prueba": {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in m.items()}}
    (OUT/"resultados.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    with open(OUT/"predicciones_prueba.csv", "w", newline="", encoding="utf-8") as f:
        esc = csv.writer(f); esc.writerow(["incumplimiento_real", "probabilidad_estimada", "prediccion"])
        for yi, pi in zip(y_pru, p_pru):
            esc.writerow([yi, round(pi, 4), 1 if pi >= umbral else 0])
    grafica_roc(y_pru, p_pru)
    texto = [
        "SCORING DE RIESGO CREDITICIO - RESULTADOS",
        f"Clientes: {len(y)} | Entrenamiento: {len(y_ent)} | Prueba: {len(y_pru)}",
        f"Tasa de incumplimiento: {sum(y)/len(y):.2%} | Umbral optimo (F1 en entrenamiento): {umbral:.2f}",
        f"AUC (prueba): {m['auc']:.4f} | Exactitud: {m['exactitud']:.2%} | "
        f"Precision: {m['precision']:.2%} | Recall: {m['recall']:.2%} | F1: {m['f1']:.4f}",
        f"Matriz de confusion: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}",
        "Coeficientes (variables estandarizadas) y odds ratio:",
    ] + [f"  {v}: {c['coeficiente']:+.4f}  (OR={c['odds_ratio']:.4f})"
         for v, c in coeficientes.items()]
    (OUT/"resultados.txt").write_text("\n".join(texto)+"\n", encoding="utf-8")
    print("\n".join(texto))

if __name__ == "__main__":
    main()
