# Retroalimentación del profesor (Rubén) sobre la Entrega 1

*Texto tal como lo compartió Felipe al inicio del proyecto (copiado del comentario general de la calificación).*

## Comentario general

**PRO 12: Cuantización post-entrenamiento en LLMs densos y Mixture-of-Experts: evaluación comparativa**

**NOTA FINAL: 4.5 / 5.0**

### Calificación por criterio

- Integrantes y formato (5%): 4.5
- Planteamiento, motivación y revisión preliminar (20%): 4.6
- Datos: fuente, licencia, estructura, variables (15%): 4.8
- Analítica descriptiva y justificación (15%): 4.6
- Revisión de literatura técnica ≥7 artículos (20%): 4.6
- Metodología y plan de evaluación (20%): 3.8
- Factibilidad, coherencia y redacción (5%): 4.5

### Fortalezas

- Las preguntas de investigación son precisas y están bien motivadas por la literatura.
- La analítica descriptiva es propia, completa y orientada a decisiones de evaluación.
- La revisión de 9 artículos es crítica y está bien hilada, y usan métricas más allá del accuracy (flips, KL).

### Aspectos a mejorar

- Escribir los nombres completos de los integrantes, jejeje, aunque lo volvieron a enviar.
- El texto es el medio y no el objeto de estudio. Refuercen el componente de lenguaje (p. ej. la degradación por idioma o por tipo de tarea lingüística).
- Especificar la grilla experimental: bits (8/4/3/2), tamaño de grupo, RTN frente a GPTQ/AWQ y si se cuantiza el router.
- Emparejar los modelos para aislar la arquitectura (OLMo frente a OLMoE, o Qwen3 denso frente a Qwen3-MoE). Llama frente a Qwen confunde familia, tamaño y arquitectura.
- Definir el protocolo de MMLU (k-shot, log-likelihood, harness) y un plan B de cómputo para el modelo de 30B.

### Sugerencias para enriquecer el proyecto y hacerlo más desafiante

- Agregar tareas generativas (GSM8K, BBH) y un benchmark en español para probar si la degradación es mayor en idiomas con menos recursos.
- Medir la tasa de cambio de expertos por capa y hacer ablations de precisión mixta (router en 16 bits, atención frente a expertos).
- IC bootstrap y McNemar sobre los flips, con varias semillas de calibración.
- Comparar RTN con un método con calibración (GPTQ/AWQ) para separar el efecto de la granularidad del efecto del algoritmo.
