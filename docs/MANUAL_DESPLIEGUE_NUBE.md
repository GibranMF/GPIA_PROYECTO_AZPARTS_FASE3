# Manual de Despliegue Local y Estrategia en la Nube (ISO/IEC 23053)

## 1. Arquitectura de Despliegue y Ciclo de Vida (ISO/IEC 23053)
Siguiendo el marco de referencia **ISO/IEC 23053** (*Framework for Artificial Intelligence Systems Using Machine Learning*), el sistema se desacopla en dos entornos independientes para garantizar reproducibilidad, bajo costo y trazabilidad:
1. **Entorno de Entrenamiento (Offline):** Ejecutado en Google Colab (`GPIA_A5.ipynb`), donde se realiza la ingesta, limpieza (91,350 registros), vectorización TF-IDF y entrenamiento de `LogisticRegression(C=10)`, serializando el artefacto final en `models/modelo_autopartes.pkl`.
2. **Entorno de Operación e Inferencia (Online):** Empaquetado en un contenedor Docker (`clasificador-autopartes:v1`) que expone la API REST en FastAPI y una interfaz web HTML en el puerto `8000`, consumiendo únicamente el archivo `.pkl` preentrenado.

---

## 2. Guía Paso a Paso de Despliegue Local con Docker

### Prerrequisitos
* **Docker Desktop** instalado y en ejecución (*Engine running*).
* Repositorio del proyecto con el artefacto `models/modelo_autopartes.pkl` presente.

### Instrucciones de Ejecución
1. **Clonar o descargar el repositorio:**
   ```bash
   git clone <URL_DE_TU_REPOSITORIO_GITHUB>
   cd GPIA_PROYECTO_AZPARTS