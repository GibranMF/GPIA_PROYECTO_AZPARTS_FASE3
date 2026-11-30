# Documento de Validación y Pruebas — Sistema de Clasificación de Autopartes y Productos (Fase 2)

## 1. Objetivo de las Pruebas
Verificar la integridad operacional, el tiempo de respuesta (latencia), el manejo de errores HTTP y el cumplimiento del umbral de confianza ($\tau = 0.50$) definido en la Fase 1 al desplegar el modelo **TF-IDF + Logistic Regression ($C=10$)** como un microservicio REST contenerizado con Docker y FastAPI.

## 2. Entorno de Ejecución
* **Arquitectura del Servicio:** API REST con FastAPI + Uvicorn (puerto `8000`) + Interfaz Web HTML integrada.
* **Artefacto Evaluado:** `models/modelo_autopartes.pkl` (91,350 registros de entrenamiento/prueba, 36 categorías, Accuracy Fase 1: `85.94%`, F1-Score ponderado: `85.57%`).
* **Contenedor:** Imagen Docker `clasificador-autopartes:v1` basada en `python:3.11-slim`.
* **Script Automatizado:** `tests/test_api.py`.

## 3. Matriz de Resultados de Pruebas Funcionales y Casos Extremos

| ID | Tipo de Prueba | Entrada Enviada (Resumen JSON) | Resultado Esperado | Resultado Real Obtenido | Latencia | Análisis y Conclusión |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HC-01** | Disponibilidad (`GET /health`) | Petición GET sin cuerpo | HTTP `200 OK` con estado activo, umbral `0.50` y metadatos | HTTP `200 OK`, `model_loaded: true`, `num_classes: 36` | < 1.0 ms | **Aprobada.** El artefacto `.pkl` carga en memoria al arrancar el contenedor sin reentrenar. |
| **PF-01** | Funcional (Autoparte típica) | `title`: "NGK Iridium IX Spark Plug BKR6EIX", `description`: "High performance iridium spark plug..." | HTTP `200`, categoría `Automotive`, confianza $\ge 0.50$ | HTTP `200`, `Automotive`, confianza **98.97%**, aceptación automática | 4.01 ms | **Aprobada.** Alta precisión semántica en terminología automotriz técnica en inglés. |
| **PF-02** | Funcional (Llanta / Rueda) | `title`: "2-Pack of 4.10/3.50-4 Wheels Diameter 10 Flat Free Solid PU Tire..." | HTTP `200`, categoría `Automotive`, confianza $\ge 0.50$ | HTTP `200`, `Automotive`, confianza **60.45%**, aceptación automática | 0.74 ms | **Aprobada.** Clasifica correctamente como autoparte aunque comparte vocabulario con ferretería industrial (`Industrial & Scientific`: 23.85%). |
| **PF-03** | Funcional (Otra categoría) | `title`: "Sony WH-1000XM5 Wireless Noise Canceling Headphones..." | HTTP `200`, categoría `All Electronics`, confianza $\ge 0.50$ | HTTP `200`, `All Electronics`, confianza **99.65%**, aceptación automática | 0.87 ms | **Aprobada.** Confirma que el clasificador multiclase discrimina correctamente entre las 36 categorías del catálogo. |
| **PE-01** | Caso Extremo (Entrada vacía) | `title`: `"   "`, `description`: `""` | Rechazo controlado HTTP `422` sin colapsar el servidor | HTTP `422 Unprocessable Entity` (`detail`: campos vacíos) | < 1.0 ms | **Aprobada.** La validación previa evita generar vectores vacíos y protege la integridad del servicio. |
| **PE-02** | Caso Extremo (Solo título) | `title`: "Michelin Defender LTX M/S All-Season Radial Tire 265/70R17", `description`: `""` | HTTP `200`, categoría `Automotive` usando solo el título | HTTP `200`, `Automotive`, confianza **69.95%**, aceptación automática | 0.65 ms | **Aprobada.** El sistema opera correctamente cuando el catálogo no dispone de descripción detallada. |
| **PE-03** | Caso Extremo (Idioma Español) | `title`: "Juego de balatas delanteras de cerámica para Nissan Versa..." | Baja confianza ($< 0.50$) y derivación a revisión manual | HTTP `200`, `Amazon Home` (**44.40%**), *"Enviar a revisión manual"* | 0.71 ms | **Aprobada (Regla de negocio).** Al estar entrenado en inglés, el umbral `0.50` detecta eficazmente la caída de certeza y evita una clasificación errónea automática. |
| **PE-04** | Caso Extremo (Emojis y símbolos) | `title`: `"🚗🔧🔥!!!@@@###$$$ 1234567890 ???***"` | Respuesta estable sin caída del contenedor | HTTP `200`, `AMAZON FASHION` (**60.19%**) | 0.68 ms | **Observación técnica.** Al no haber palabras del vocabulario TF-IDF, el vector queda en ceros y el modelo asigna la clase con mayor sesgo base (*intercept*). Se documenta como mejora futura filtrar entradas sin caracteres alfabéticos. |
| **PE-05** | Caso Extremo (Texto de 3,000 palabras) | `title`: "Heavy Duty Automotive Oil Filter...", `description`: texto repetido 350 veces | HTTP `200`, categoría `Automotive` sin degradación de latencia | HTTP `200`, `Automotive`, confianza **57.31%**, aceptación automática | 1.51 ms | **Aprobada.** La proyección dispersa de TF-IDF mantiene tiempos de respuesta inferiores a 2 ms incluso ante textos masivos. |

## 4. Análisis de Latencia, Estabilidad y Conclusiones
* **Rendimiento en Tiempo Real:** El tiempo promedio de inferencia observado fue de **1.31 ms** (rango de `0.65 ms` a `4.01 ms`), lo que permite atender cientos de solicitudes por segundo en un solo contenedor ligero sin necesidad de GPU.
* **Eficacia del Umbral de Confianza ($\tau = 0.50$):** Coherente con el análisis de la Fase 1 (donde $\tau = 0.50$ conserva el `92.71%` de cobertura automática), la prueba `PE-03` demostró que el sistema bloquea predicciones inciertas cuando recibe textos fuera de distribución (idioma español), protegiendo la calidad del catálogo en producción.
* **Oportunidad de Mejora Identificada:** A partir del caso extremo `PE-04` (símbolos y emojis), se recomienda incorporar en la versión `1.1.0` una expresión regular previa (`re.search(r'[a-zA-Z]{2,}', text)`) para rechazar entradas sin texto legible antes de invocar `predict_proba()`.