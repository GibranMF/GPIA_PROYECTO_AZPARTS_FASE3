import time
import joblib
import numpy as np
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# 1. Cargar el artefacto entrenado al iniciar el servidor
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "modelo_autopartes.pkl"

if not MODEL_PATH.exists():
    raise RuntimeError(f"No se encontró el archivo del modelo en: {MODEL_PATH}")

artefacto = joblib.load(MODEL_PATH)
vectorizer = artefacto["vectorizer"]
model = artefacto["model"]
CLASSES = artefacto["classes"]
THRESHOLD = artefacto.get("threshold", 0.50)
METADATA = artefacto.get("metadata", {})

app = FastAPI(
    title="API de Clasificación de Autopartes y Productos",
    description="Servicio de inferencia basado en TF-IDF + Logistic Regression (Fase 2)",
    version="1.0.0"
)

# 2. Esquemas de entrada y salida JSON
class ProductInput(BaseModel):
    title: str = Field(..., example="Bosch QuietCast Premium Disc Brake Pad Set")
    description: Optional[str] = Field(
        default="",
        example="Front ceramic brake pads for Toyota Camry and Honda Accord, low dust and quiet braking."
    )

class PredictionOutput(BaseModel):
    predicted_category: str
    confidence: float
    meets_threshold: bool
    threshold_used: float
    status_decision: str
    top_3_predictions: List[dict]
    latency_ms: float

class BatchInput(BaseModel):
    products: List[ProductInput]

# 3. Lógica de inferencia
def run_inference(title: str, description: str = "") -> dict:
    start_time = time.perf_counter()

    title_clean = (title or "").strip()
    desc_clean = (description or "").strip()
    combined_text = f"{title_clean} {desc_clean}".strip()

    if not combined_text:
        raise HTTPException(
            status_code=422,
            detail="El título y la descripción no pueden estar completamente vacíos."
        )

    X_vec = vectorizer.transform([combined_text])
    probs = model.predict_proba(X_vec)[0]

    top3_idx = np.argsort(probs)[::-1][:3]
    best_idx = top3_idx[0]
    best_category = str(CLASSES[best_idx])
    best_prob = float(probs[best_idx])

    meets_thresh = best_prob >= THRESHOLD
    decision = (
        "Clasificación automática aceptada"
        if meets_thresh
        else "Baja confianza (< 0.50): Enviar a revisión manual"
    )

    top_3 = [
        {"category": str(CLASSES[i]), "probability": round(float(probs[i]), 4)}
        for i in top3_idx
    ]

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "predicted_category": best_category,
        "confidence": round(best_prob, 4),
        "meets_threshold": meets_thresh,
        "threshold_used": THRESHOLD,
        "status_decision": decision,
        "top_3_predictions": top_3,
        "latency_ms": latency_ms
    }

# 4. Endpoints de la API
@app.get("/health")
def health_check():
    return {
        "status": "OK",
        "model_loaded": True,
        "threshold": THRESHOLD,
        "num_classes": len(CLASSES),
        "metadata": METADATA
    }

@app.post("/predict", response_model=PredictionOutput)
def predict_product(product: ProductInput):
    return run_inference(product.title, product.description)

@app.post("/predict_batch")
def predict_batch(batch: BatchInput):
    if not batch.products:
        raise HTTPException(status_code=422, detail="La lista de productos está vacía.")
    results = [run_inference(p.title, p.description) for p in batch.products]
    return {"total_processed": len(results), "predictions": results}

# 5. Frontend HTML sencillo integrado
@app.get("/", response_class=HTMLResponse)
def frontend_ui():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Clasificador de Autopartes - IA</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 720px; margin: 40px auto; padding: 20px; background: #f4f6f9; color: #222; }
            .card { background: #fff; padding: 25px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
            h1 { margin-top: 0; font-size: 22px; color: #1a365d; }
            label { display: block; font-weight: bold; margin-top: 15px; margin-bottom: 5px; }
            input, textarea { width: 100%; padding: 10px; border: 1px solid #ccc; border-radius: 5px; box-sizing: border-box; font-size: 14px; }
            button { margin-top: 18px; padding: 12px 20px; background: #2b6cb0; color: white; border: none; border-radius: 5px; font-size: 15px; cursor: pointer; }
            button:hover { background: #2c5282; }
            .result { margin-top: 20px; padding: 15px; border-radius: 6px; background: #edf2f7; display: none; }
            .badge-ok { color: #22543d; font-weight: bold; }
            .badge-warn { color: #9c4221; font-weight: bold; }
            .links { margin-top: 15px; font-size: 13px; }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>Clasificador Automático de Autopartes y Productos</h1>
            <p>Ingresa el título y descripción del producto para clasificarlo en una de las 36 categorías del catálogo.</p>

            <label for="title">Título del producto *</label>
            <input type="text" id="title" placeholder="Ej: Bosch QuietCast Ceramic Disc Brake Pad Set">

            <label for="description">Descripción del producto</label>
            <textarea id="description" rows="3" placeholder="Ej: Front brake pads compatible with Nissan Versa and Sentra, low dust"></textarea>

            <button onclick="clasificar()">Clasificar Producto</button>

            <div id="resultado" class="result"></div>

            <div class="links">
                Documentación interactiva API: <a href="/docs" target="_blank">/docs (Swagger UI)</a> |
                Estado del servidor: <a href="/health" target="_blank">/health</a>
            </div>
        </div>

        <script>
            async function clasificar() {
                const title = document.getElementById('title').value;
                const description = document.getElementById('description').value;
                const resDiv = document.getElementById('resultado');

                resDiv.style.display = 'block';
                resDiv.innerHTML = 'Procesando inferencia...';

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ title, description })
                    });
                    const data = await response.json();

                    if (!response.ok) {
                        resDiv.innerHTML = '<strong>Error:</strong> ' + (data.detail || 'Entrada inválida');
                        return;
                    }

                    const badgeClass = data.meets_threshold ? 'badge-ok' : 'badge-warn';
                    const top3Html = data.top_3_predictions
                        .map(item => `<li>${item.category}: ${(item.probability * 100).toFixed(2)}%</li>`)
                        .join('');

                    resDiv.innerHTML = `
                        <p><strong>Categoría predicha:</strong> ${data.predicted_category}</p>
                        <p><strong>Confianza:</strong> ${(data.confidence * 100).toFixed(2)}% (Umbral: ${data.threshold_used})</p>
                        <p class="${badgeClass}">${data.status_decision}</p>
                        <p><strong>Top 3 probabilidades:</strong></p>
                        <ul>${top3Html}</ul>
                        <p><small>Latencia de inferencia: ${data.latency_ms} ms</small></p>
                    `;
                } catch (err) {
                    resDiv.innerHTML = '<strong>Error de conexión con la API.</strong>';
                }
            }
        </script>
    </body>
    </html>
    """