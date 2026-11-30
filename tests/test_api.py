import requests

BASE_URL = "http://localhost:8000"

print("=" * 80)
print("EJECUTANDO SUITE DE PRUEBAS FUNCIONALES Y CASOS EXTREMOS")
print("=" * 80)

# 1. Prueba de estado del servidor (/health)
r_health = requests.get(f"{BASE_URL}/health")
print(f"\n[PRUEBA 1 - Health Check] HTTP {r_health.status_code} -> {r_health.json()['status']}")

# Casos de prueba funcionales y extremos
casos = [
    {
        "id": "PF-01",
        "tipo": "Funcional (Autoparte típica)",
        "payload": {
            "title": "NGK Iridium IX Spark Plug BKR6EIX",
            "description": "High performance iridium spark plug for automotive engine ignition and fuel efficiency."
        }
    },
    {
        "id": "PF-02",
        "tipo": "Funcional (Llanta / Rueda)",
        "payload": {
            "title": "2-Pack of 4.10/3.50-4 Wheels Diameter 10 Flat Free Solid PU Tire Steel Rim",
            "description": "Made of high-density polyurethane foam, stronger and more durable, does not leave marks on the ground."
        }
    },
    {
        "id": "PF-03",
        "tipo": "Funcional (Otra categoría - Electrónica)",
        "payload": {
            "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
            "description": "Over-ear Bluetooth headphones with 30 hours battery life and built-in microphone for calls."
        }
    },
    {
        "id": "PE-01",
        "tipo": "Caso Extremo (Entrada vacía)",
        "payload": {
            "title": "   ",
            "description": ""
        }
    },
    {
        "id": "PE-02",
        "tipo": "Caso Extremo (Solo título sin descripción)",
        "payload": {
            "title": "Michelin Defender LTX M/S All-Season Radial Tire 265/70R17",
            "description": ""
        }
    },
    {
        "id": "PE-03",
        "tipo": "Caso Extremo (Idioma Español - Fuera de distribución)",
        "payload": {
            "title": "Juego de balatas delanteras de cerámica para Nissan Versa",
            "description": "Pastillas de freno de bajo ruido y alta durabilidad para sistema de frenado automotriz."
        }
    },
    {
        "id": "PE-04",
        "tipo": "Caso Extremo (Caracteres especiales y emojis)",
        "payload": {
            "title": "🚗🔧🔥!!!@@@###$$$ 1234567890 ???***",
            "description": "~~~^^^&&&((()))___+++==="
        }
    },
    {
        "id": "PE-05",
        "tipo": "Caso Extremo (Texto excesivamente largo - 3,000 palabras)",
        "payload": {
            "title": "Heavy Duty Automotive Oil Filter Replacement",
            "description": ("Synthetic blend motor oil filter high filtration efficiency engine protection " * 350)
        }
    }
]

for c in casos:
    resp = requests.post(f"{BASE_URL}/predict", json=c["payload"])
    print(f"\n[{c['id']}] {c['tipo']}")
    print(f"  HTTP Status : {resp.status_code}")
    if resp.status_code == 200:
        data = resp.json()
        print(f"  Predicción  : {data['predicted_category']}")
        print(f"  Confianza   : {data['confidence']*100:.2f}% | Umbral >= {data['threshold_used']}: {data['meets_threshold']}")
        print(f"  Decisión    : {data['status_decision']}")
        print(f"  Latencia    : {data['latency_ms']} ms")
    else:
        print(f"  Respuesta   : {resp.json()}")