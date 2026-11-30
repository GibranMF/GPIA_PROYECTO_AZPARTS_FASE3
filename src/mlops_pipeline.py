import json
import os
import re
import shutil
from datetime import datetime
import joblib

MODEL_BASE_PATH = "models/modelo_autopartes.pkl"
REGISTRY_DIR = "models/registry"
AUDIT_LOG_PATH = "evidencias/auditoria_mlops.json"

os.makedirs(REGISTRY_DIR, exist_ok=True)
os.makedirs("evidencias", exist_ok=True)


def validar_texto_alfanumerico(texto: str) -> bool:
    """Optimización v1.1.0: Rechaza entradas de solo emojis/símbolos sin palabras reales."""
    return bool(re.search(r"[a-zA-Z0-9áéíóúÁÉÍÓÚñÑ]{2,}", texto or ""))


def ejecutar_pipeline_mlops():
    print("=" * 75)
    print("INICIANDO PIPELINE AUTOMATIZADO MLOPS: AUDITORÍA Y VERSIONADO")
    print("=" * 75)

    if not os.path.exists(MODEL_BASE_PATH):
        raise FileNotFoundError(f"No se encontró el artefacto base en {MODEL_BASE_PATH}")

    # 1. Cargar artefacto actual (v1.0.0)
    artefacto = joblib.load(MODEL_BASE_PATH)
    vectorizer = artefacto["vectorizer"]
    model = artefacto["model"]
    threshold = float(artefacto.get("threshold", 0.50))
    clases = list(artefacto.get("classes", model.classes_))

    # 2. Simulación de lote de monitoreo en producción (auditoría de deriva y casos extremos)
    lote_monitoreo = [
        {"id": "MON-01", "text": "NGK Iridium IX Spark Plug BKR6EIX engine ignition"},
        {"id": "MON-02", "text": "Michelin Defender LTX All-Season Radial Tire 265/70R17"},
        {"id": "MON-03", "text": "Sony WH-1000XM5 Wireless Noise Canceling Headphones"},
        {"id": "MON-04", "text": "Juego de balatas delanteras de ceramica para Nissan Versa"},
        {"id": "MON-05", "text": "🚗🔧🔥!!!@@@###$$$ 12345 ???***"}
    ]

    resultados_auditoria = []
    revision_manual_count = 0
    rechazados_filtro_count = 0

    for item in lote_monitoreo:
        txt = item["text"]
        if not validar_texto_alfanumerico(txt):
            rechazados_filtro_count += 1
            resultados_auditoria.append({
                "id": item["id"],
                "status": "REJECTED_PREFILTER_V1_1",
                "reason": "Entrada sin tokens alfanuméricos válidos (optimización PE-04)"
            })
            continue

        X_vec = vectorizer.transform([txt])
        probs = model.predict_proba(X_vec)[0]
        max_idx = probs.argmax()
        conf = float(probs[max_idx])
        pred = str(clases[max_idx])
        auto_ok = conf >= threshold

        if not auto_ok:
            revision_manual_count += 1

        resultados_auditoria.append({
            "id": item["id"],
            "predicted_category": pred,
            "confidence": round(conf, 4),
            "meets_threshold": auto_ok,
            "action": "AUTO_ACCEPTED" if auto_ok else "MANUAL_REVIEW_QUEUE"
        })

    # 3. Registro y versionado del artefacto optimizado (v1.1.0)
    version_tag = "v1.1.0"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    versioned_model_path = os.path.join(REGISTRY_DIR, f"modelo_autopartes_{version_tag}.pkl")

    artefacto["version"] = version_tag
    artefacto["updated_at"] = timestamp
    artefacto["prefilter_alphanumeric"] = True
    artefacto["optimization_notes"] = "Filtro pre-inferencia para entradas sin palabras válidas y monitoreo de deriva."

    joblib.dump(artefacto, versioned_model_path, compress=3)
    shutil.copy2(versioned_model_path, os.path.join(REGISTRY_DIR, "latest_production.pkl"))

    # 4. Guardar bitácora de auditoría MLOps
    reporte_auditoria = {
        "pipeline_execution_timestamp": timestamp,
        "model_version": version_tag,
        "artifact_path": versioned_model_path,
        "num_classes": len(clases),
        "threshold_tau": threshold,
        "monitoring_summary": {
            "total_requests_audited": len(lote_monitoreo),
            "auto_accepted": len(lote_monitoreo) - revision_manual_count - rechazados_filtro_count,
            "manual_review_drift_alerts": revision_manual_count,
            "prefilter_blocked_noise": rechazados_filtro_count
        },
        "audit_details": resultados_auditoria
    }

    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(reporte_auditoria, f, indent=2, ensure_ascii=False)

    print(f"[OK] Artefacto versionado generado : {versioned_model_path}")
    print(f"[OK] Bitácora de auditoría guardada: {AUDIT_LOG_PATH}")
    print(f"[MÉTRICAS] Auto-aceptadas: {reporte_auditoria['monitoring_summary']['auto_accepted']} | "
          f"Revisión manual (Drift): {revision_manual_count} | "
          f"Bloqueadas por pre-filtro v1.1: {rechazados_filtro_count}")
    print("=" * 75)


if __name__ == "__main__":
    ejecutar_pipeline_mlops()