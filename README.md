# Clasificador Inteligente de Autopartes y Catálogos E-Commerce (End-to-End MLOps)

Solución de **Procesamiento de Lenguaje Natural (NLP)** y **Machine Learning** desplegada en microservicios contenedores para automatizar la clasificación multiclase de productos automotrices y de catálogo general en **36 categorías**, integrando gobernanza de confianza operativa ($\tau = 0.50$), monitoreo de deriva (*Data Drift*) y flujo CI/CD bajo **GitOps**.

---

## 1. Problema de Negocio y Valor Estratégico
* **Problemática:** El catalogado manual de miles de referencias de autopartes y productos comerciales genera cuellos de botella operativos, inconsistencias de etiquetado y retrasos en la publicación de inventarios en plataformas de comercio electrónico.
* **Solución Propuesta:** Un sistema automatizado de clasificación basado en texto (`título + descripción`) capaz de asignar categorías en tiempo real con latencia inferior a **2 ms**, aplicando un umbral de certeza ($\tau = 0.50$) que automatiza el **92.71%** del catálogo y deriva únicamente los casos ambiguos a revisión humana.
* **Impacto Operativo:** Reducción drástica del tiempo de catalogado manual, estandarización de taxonomías en 36 categorías y operación de bajo costo computacional sin requerir GPU.

---

## 2. Evolución del Proyecto (Fases 1, 2 y 3)
1. **Fase 1 — Viabilidad, Datos y Modelado (`Notebooks/GPIA_A5.ipynb`):**
   * Limpieza y depuración de **91,350 registros** del dataset `AMAZON-Products-2023`.
   * Vectorización `TfidfVectorizer(max_features=5000, stop_words="english")` y entrenamiento comparativo, seleccionando `LogisticRegression(C=10, max_iter=1000)` por su balance óptimo entre precisión y velocidad de inferencia.
   * Definición de gobernanza operativa mediante el umbral $\tau = 0.50$.
2. **Fase 2 — Arquitectura API y Contenerización (`src/app.py`, `Dockerfile`):**
   * Exposición de microservicio REST con **FastAPI** (`/health`, `/predict`, `/predict_batch`) e interfaz web HTML integrada (`GET /`).
   * Empaquetado reproducible en imagen Docker (`python:3.11-slim`) con validación automatizada de 8 escenarios funcionales y casos extremos (`tests/test_api.py`).
3. **Fase 3 — Automatización MLOps, Auditoría y GitOps (`src/mlops_pipeline.py`, `.github/workflows/ci_mlops.yml`):**
   * Implementación de registro y versionado de artefactos (`models/registry/modelo_autopartes_v1.1.0.pkl`).
   * Auditoría automatizada de predicciones y detección de deriva (*Data Drift*) mediante `evidencias/auditoria_mlops.json`.
   * Integración continua con **GitHub Actions** para validar pipeline, pruebas y construcción del contenedor en cada `push`.

---

## 3. Stack Tecnológico y Arquitectura
* **Lenguaje y ML:** Python 3.11, `scikit-learn 1.6.1`, `joblib`, `numpy`.
* **Backend y Frontend:** FastAPI, Uvicorn, Pydantic, HTML5/CSS3/JS integrado.
* **Contenerización y PaaS:** Docker (`python:3.11-slim`), `Procfile` (listo para Google Cloud Run / AWS App Runner / Render).
* **MLOps y CI/CD:** Registro de versiones de modelos (`models/registry/`), auditoría JSON automatizada y GitHub Actions (`.github/workflows/ci_mlops.yml`).
* **Marco Normativo:** Alineado con **ISO/IEC 23053** (*Framework for AI Systems Using Machine Learning*).

---

## 4. Resultados Clave y Métricas de Operación
| Dimensión | Métrica / Indicador | Resultado Obtenido | Impacto / Interpretación |
| :--- | :--- | :--- | :--- |
| **Calidad del Modelo** | Accuracy / F1-Score Ponderado | **85.94% / 85.57%** | Alta capacidad de discriminación en 36 categorías multiclase. |
| **Gobernanza Operativa** | Cobertura Automática ($\tau \ge 0.50$) | **92.71%** | Solo el 7.29% de casos de baja certeza requieren revisión manual. |
| **Rendimiento en Producción** | Latencia Promedio de Inferencia | **1.31 ms** *(0.65 – 4.01 ms)* | Respuesta instantánea en CPU estándar sin hardware especializado. |
| **Resiliencia y Seguridad** | Manejo de Casos Extremos | **HTTP 200 / HTTP 422** | Rechaza entradas vacías, soporta textos de 3,000 palabras y detecta idioma fuera de distribución. |

---

## 5. Decisiones Técnicas y Lecciones Aprendidas
* **Por qué TF-IDF + Regresión Logística frente a Deep Learning:** Permite inferencias en ~1.3 ms con un artefacto de ~2.5 MB y 512 MB de RAM, reduciendo costos de infraestructura en nube PaaS en más de un 80% frente a modelos pesados.
* **Por qué Contenerización Estrictra (`scikit-learn==1.6.1`):** Durante la auditoría MLOps en host local (`scikit-learn 1.9.1`), se detectaron advertencias de compatibilidad de serialización (`InconsistentVersionWarning`), confirmando el valor crítico de Docker para garantizar reproducibilidad exacta.
* **Mejora Continua (`v1.0.0` $\rightarrow$ `v1.1.0`):** Tras detectar en pruebas extremas (`PE-04`) que cadenas compuestas exclusivamente por emojis generaban vectores nulos resueltos por sesgo base, se incorporó un filtro alfanumérico pre-inferencia en el pipeline MLOps.

---

## 6. Estructura del Repositorio y Ejecución Rápida
* `.github/workflows/ci_mlops.yml` — Pipeline de Integración Continua (GitOps).
* `Notebooks/GPIA_A5.ipynb` — Entrenamiento, evaluación y serialización inicial.
* `src/app.py` — API REST FastAPI e interfaz web HTML.
* `src/mlops_pipeline.py` — Pipeline automatizado de auditoría, detección de deriva y versionado.
* `models/` — Artefacto base (`modelo_autopartes.pkl`) y registro versionado (`registry/modelo_autopartes_v1.1.0.pkl`).
* `tests/test_api.py` — Suite de pruebas funcionales y casos extremos.
* `evidencias/` — Bitácora JSON de auditoría MLOps y capturas del ciclo de despliegue.

```bash
# Levantar el servicio localmente con Docker
git clone [https://github.com/GibranMF/GPIA_PROYECTO_AZPARTS.git](https://github.com/GibranMF/GPIA_PROYECTO_AZPARTS_FASE3.git)
cd GPIA_PROYECTO_AZPARTS_FASE3
docker build -t clasificador-autopartes:v1 .
docker run -d -p 8000:8000 --name api-autopartes clasificador-autopartes:v1
