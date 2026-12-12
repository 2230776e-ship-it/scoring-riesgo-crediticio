# Scoring de Riesgo Crediticio con Regresión Logística

**Gisela Yamilet Cruz Herrera**
Actuaría y Ciencia de Datos — Universidad Michoacana de San Nicolás de Hidalgo (UMSNH)
Documento teórico y metodológico — Portafolio Profesional en GitHub

## Resumen

Modelo de clasificación que estima la probabilidad de incumplimiento de un crédito a partir de variables del solicitante, implementado desde cero en Python (sin librerías de machine learning) y evaluado con AUC, precisión, recall y F1 sobre datos de prueba.

## 1. Porqué: problemática y contexto

Las instituciones financieras deben decidir si otorgan un crédito sin conocer de antemano si el solicitante pagará. Una decisión basada solo en criterios subjetivos es inconsistente: puede rechazar clientes solventes (pérdida de ingreso) o aprobar clientes que incumplirán (pérdida de capital y costo de cobranza).

El scoring crediticio convierte esa decisión en un problema estadístico: estimar, con información observable del solicitante, la probabilidad de incumplimiento y usarla para ordenar a los clientes por riesgo.

## 2. Para qué: objetivo e impacto

Construir un modelo interpretable que estime la probabilidad de incumplimiento, cuantifique qué variables aumentan o reducen el riesgo y demuestre su capacidad de discriminación en datos no usados para entrenarlo.

El impacto práctico es directo: con una probabilidad estimada, la institución puede fijar umbrales de aprobación, tasas diferenciadas por riesgo y límites de crédito proporcionales a la capacidad de pago.

## 3. Cómo: marco teórico

### Regresión logística

La regresión logística modela la probabilidad de un evento binario Y (1 = incumplimiento) mediante la función sigmoide: p(x) = 1 / (1 + exp(-(b + w·x))). El término b + w·x es el logaritmo de la razón de momios (log-odds), por lo que cada coeficiente w_j se interpreta multiplicativamente: exp(w_j) es el odds ratio, es decir, por cuánto se multiplican los momios de incumplimiento cuando la variable aumenta en una unidad (aquí, una desviación estándar, porque las variables se estandarizan).

Los parámetros se estiman maximizando la log-verosimilitud, equivalente a minimizar la entropía cruzada. En este proyecto la optimización se realiza con descenso de gradiente y una penalización L2 pequeña que estabiliza los coeficientes.

### Evaluación de un clasificador

La exactitud por sí sola engaña cuando las clases están desbalanceadas. Por eso se reportan precisión (de los clientes marcados como riesgosos, cuántos incumplen), recall (de los que incumplen, cuántos detecta el modelo), F1 (media armónica de ambas) y el área bajo la curva ROC (AUC), que mide la capacidad del modelo para ordenar a un cliente que incumple por encima de uno que paga, independientemente del umbral elegido. Un AUC de 0.5 equivale al azar y 1.0 a discriminación perfecta.

## 4. Metodología paso a paso

1. Generación de una base sintética reproducible de 1,200 créditos con semilla fija, con estructura y relaciones realistas entre variables; no contiene datos personales.
2. División estratificada 75% entrenamiento / 25% prueba, conservando la tasa de incumplimiento en ambos conjuntos.
3. Estandarización de variables usando solo la media y desviación del conjunto de entrenamiento, para evitar fuga de información.
4. Entrenamiento de la regresión logística por descenso de gradiente (3,000 iteraciones, tasa 0.1, penalización L2 de 0.001).
5. Selección del umbral de clasificación que maximiza F1 en el conjunto de entrenamiento y evaluación final en el conjunto de prueba, con AUC calculado por el estadístico de rangos de Mann-Whitney.
6. Interpretación de coeficientes mediante odds ratios.

## 5. Datos y variables

Archivo `data/creditos.csv`. Datos sintéticos reproducibles con semilla fija, generados para este portafolio con estructura y relaciones realistas; no contienen información personal.

| Variable | Descripción |
|---|---|
| `edad` | Edad del solicitante (años) |
| `ingreso_mensual` | Ingreso mensual (MXN) |
| `antiguedad_laboral_meses` | Antigüedad en el empleo actual (meses) |
| `razon_deuda_ingreso` | Proporción del ingreso comprometida en deudas (0 a 1) |
| `atrasos_previos` | Número de atrasos de pago previos |
| `monto_solicitado` | Monto del crédito solicitado (MXN) |
| `incumplimiento` | Variable objetivo: 1 si incumplió, 0 si pagó |

## 6. Resultados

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

## 7. Interpretación

El modelo alcanza un AUC de 0.7915 en datos de prueba, muy por encima del 0.5 del azar, lo que indica buena capacidad para ordenar clientes por riesgo. Con el umbral óptimo de 0.26 (elegido maximizando F1 en entrenamiento, no en prueba) detecta el 60.00% de los incumplimientos (recall) con una precisión de 47.37%: de cada 100 clientes marcados como riesgosos, aproximadamente 47 efectivamente incumplen.

La variable de mayor peso es atrasos previos (odds ratio 1.92 por desviación estándar), seguida de ingreso mensual. Los signos de los coeficientes son consistentes con la teoría crediticia: mayor carga de deuda y más atrasos previos aumentan el riesgo, mientras que mayor ingreso y antigüedad laboral lo reducen.

En la práctica, el umbral que maximiza F1 es un punto de partida, no una obligación: si el costo de aprobar a un cliente que incumple es mayor que el de rechazar a uno bueno, conviene bajar el umbral y aceptar más falsos positivos a cambio de mayor recall. La probabilidad estimada permite tomar esa decisión de forma explícita y cuantificada.

## 8. Limitaciones

- Los datos son sintéticos y reproducibles (semilla fija documentada en el código de generación del portafolio): reproducen estructura y relaciones realistas para demostrar la metodología, pero ningún resultado debe usarse para decisiones reales sin recalibrar con datos de la institución.
- El análisis es univariado por segmento o con un solo modelo base; con datos reales convendría contrastar modelos alternativos (por ejemplo, modelos lineales generalizados en tarificación o métodos de machine learning en scoring) y validar estabilidad temporal.
- No se incorporan variables externas (macroeconomía, precios de la competencia, cambios regulatorios) que en la práctica pueden mover los resultados.

## 9. Conclusiones

El proyecto cumple su objetivo con un procedimiento reproducible de principio a fin: cualquier persona puede clonar el repositorio, ejecutar un solo comando y obtener exactamente los resultados reportados en este documento. La metodología es la misma que se aplica en la práctica profesional del área, y el paso siguiente natural sería recalibrarla con datos reales de una institución.

## Referencias

- Hosmer, D. W., Lemeshow, S. y Sturdivant, R. X. (2013). Applied Logistic Regression (3.ª ed.). Wiley.
- Siddiqi, N. (2017). Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards (2.ª ed.). Wiley.
- James, G., Witten, D., Hastie, T. y Tibshirani, R. (2021). An Introduction to Statistical Learning (2.ª ed.). Springer.
