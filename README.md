# Scoring de Riesgo Crediticio con Regresión Logística

**Autora:** Gisela Yamilet Cruz Herrera — Actuaría y Ciencia de Datos, Universidad Michoacana de San Nicolás de Hidalgo (UMSNH)

## Resumen ejecutivo

Modelo de clasificación que estima la probabilidad de incumplimiento de un crédito a partir de variables del solicitante, implementado desde cero en Python (sin librerías de machine learning) y evaluado con AUC, precisión, recall y F1 sobre datos de prueba.

## Resultados clave

| Indicador | Valor |
|---|---|
| Clientes analizados | 1,200 (entrenamiento 901, prueba 299) |
| Tasa de incumplimiento | 20.08% |
| AUC en prueba | 0.7915 |
| Umbral óptimo (F1 en entrenamiento) | 0.26 |
| Exactitud / Precisión / Recall / F1 | 78.60% / 47.37% / 60.00% / 0.5294 |
| Matriz de confusión (TP/FP/FN/TN) | 36 / 40 / 24 / 199 |
| Coeficiente atrasos_previos | +0.6537 (odds ratio 1.9227) |
| Coeficiente ingreso_mensual | -0.5029 (odds ratio 0.6048) |
| Coeficiente razon_deuda_ingreso | +0.4909 (odds ratio 1.6339) |
| Coeficiente monto_solicitado | +0.3071 (odds ratio 1.3595) |
| Coeficiente antiguedad_laboral_meses | -0.2475 (odds ratio 0.7808) |
| Coeficiente edad | -0.2125 (odds ratio 0.8086) |

## Estructura del repositorio

```
.
├── README.md                  <- este archivo
├── requirements.txt           <- dependencias (solo matplotlib opcional)
├── data/
│   └── creditos.csv            <- datos de entrada
├── docs/
│   ├── documento_teorico.pdf  <- justificación, marco teórico y metodología
│   └── documento_teorico.md   <- misma versión en Markdown
├── src/
│   └── scoring_riesgo_crediticio.py          <- código principal
└── outputs/                   <- resultados generados al ejecutar
```

## Requisitos

- Python 3.10 o superior. El código usa únicamente la biblioteca estándar.
- Opcional: `matplotlib` para generar la gráfica en `outputs/` (`pip install -r requirements.txt`).

## Cómo ejecutarlo

Desde la raíz del repositorio:

```bash
python src/scoring_riesgo_crediticio.py
```

El programa lee `data/creditos.csv` con rutas relativas, imprime los resultados en pantalla y guarda en `outputs/` los archivos `resultados.txt`, `resultados.json` y las tablas/gráficas del proyecto. No requiere rutas locales ni configuración adicional.

## Datos

Archivo `data/creditos.csv`. Datos sintéticos reproducibles con semilla fija, generados para este portafolio con estructura realista; no contienen información personal.

| Variable | Descripción |
|---|---|
| `edad` | Edad del solicitante (años) |
| `ingreso_mensual` | Ingreso mensual (MXN) |
| `antiguedad_laboral_meses` | Antigüedad en el empleo actual (meses) |
| `razon_deuda_ingreso` | Proporción del ingreso comprometida en deudas (0 a 1) |
| `atrasos_previos` | Número de atrasos de pago previos |
| `monto_solicitado` | Monto del crédito solicitado (MXN) |
| `incumplimiento` | Variable objetivo: 1 si incumplió, 0 si pagó |

## Metodología (resumen)

1. Generación de una base sintética reproducible de 1,200 créditos con semilla fija, con estructura y relaciones realistas entre variables; no contiene datos personales.
2. División estratificada 75% entrenamiento / 25% prueba, conservando la tasa de incumplimiento en ambos conjuntos.
3. Estandarización de variables usando solo la media y desviación del conjunto de entrenamiento, para evitar fuga de información.
4. Entrenamiento de la regresión logística por descenso de gradiente (3,000 iteraciones, tasa 0.1, penalización L2 de 0.001).
5. Selección del umbral de clasificación que maximiza F1 en el conjunto de entrenamiento y evaluación final en el conjunto de prueba, con AUC calculado por el estadístico de rangos de Mann-Whitney.
6. Interpretación de coeficientes mediante odds ratios.

El detalle completo (porqué, para qué y cómo), el marco teórico con fórmulas, la interpretación de resultados y las limitaciones están en [`docs/documento_teorico.pdf`](docs/documento_teorico.pdf).

## Limitaciones

- Los datos son sintéticos y reproducibles (semilla fija documentada en el código de generación del portafolio): reproducen estructura y relaciones realistas para demostrar la metodología, pero ningún resultado debe usarse para decisiones reales sin recalibrar con datos de la institución.
- El análisis es univariado por segmento o con un solo modelo base; con datos reales convendría contrastar modelos alternativos (por ejemplo, modelos lineales generalizados en tarificación o métodos de machine learning en scoring) y validar estabilidad temporal.
- No se incorporan variables externas (macroeconomía, precios de la competencia, cambios regulatorios) que en la práctica pueden mover los resultados.
