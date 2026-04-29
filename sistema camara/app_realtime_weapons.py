import os
import cv2
import time
import json
import uuid
import threading
import queue
import pandas as pd
import streamlit as st

from pathlib import Path
from datetime import datetime, timezone
from ultralytics import YOLO
from google import genai
from google.genai import types
from supabase import create_client, Client
from dotenv import load_dotenv

# =========================
# CONFIGURACIÓN GENERAL
# =========================

APP_DIR = Path(__file__).resolve().parent

load_dotenv(APP_DIR / ".env")

REAL_MODEL_PATH = Path(
    "/home/lemarsito/Documentos/2026 - 1/ANALITICA/VIDEO_GUIA/"
    "padel-vision-analytics-light/runs/detect/runs_weapon_detector/"
    "seguridad_personas_armas_rapido/weights/best.pt"
)

CANDIDATE_MODEL_PATHS = [
    REAL_MODEL_PATH,
    APP_DIR / "runs" / "detect" / "runs_weapon_detector" / "seguridad_personas_armas_rapido" / "weights" / "best.pt",
    APP_DIR / "runs_weapon_detector" / "seguridad_personas_armas_rapido" / "weights" / "best.pt",
    APP_DIR / "weights" / "best.pt",
    APP_DIR / "best.pt",
]

ALERTS_LOG_PATH = APP_DIR / "alerts_log.csv"
SNAPSHOTS_DIR = APP_DIR / "snapshots"
SNAPSHOTS_DIR.mkdir(exist_ok=True)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()

# Para MVP local puedes usar SUPABASE_SERVICE_KEY.
# Si vas a desplegar esto en una app pública, NO expongas la service_role key:
# usa SUPABASE_ANON_KEY + RLS, o una Edge Function/backend pequeño.
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()
SUPABASE_KEY = SUPABASE_SERVICE_KEY or SUPABASE_ANON_KEY

SUPABASE_KEY_TYPE = "service_role" if SUPABASE_SERVICE_KEY else ("anon" if SUPABASE_ANON_KEY else "sin_key")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "security-snapshots").strip()
SUPABASE_RETRY_SECONDS = int(os.getenv("SUPABASE_RETRY_SECONDS", "10"))
HEARTBEAT_INTERVAL_SECONDS = int(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "15"))

DEFAULT_CAMERA_ID = os.getenv("CAMERA_ID", "camara-001")
DEFAULT_CAMERA_NAME = os.getenv("CAMERA_NAME", "Cámara principal")
DEFAULT_CAMERA_DESCRIPTION = os.getenv("CAMERA_DESCRIPTION", "Cámara conectada al agente Streamlit")
DEFAULT_CAMERA_LAT = os.getenv("CAMERA_LAT", "")
DEFAULT_CAMERA_LON = os.getenv("CAMERA_LON", "")
DEFAULT_CAMERA_ADDRESS = os.getenv("CAMERA_ADDRESS", "")
DEFAULT_CAMERA_ZONE = os.getenv("CAMERA_ZONE", "")
DEFAULT_REVIEWER_NAME = os.getenv("REVIEWER_NAME", "Operador MVP")


def get_default_model_path() -> Path:
    for path in CANDIDATE_MODEL_PATHS:
        if path.exists():
            return path
    return REAL_MODEL_PATH


st.set_page_config(
    page_title="Sistema Inteligente de Seguridad",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Sistema Inteligente de Seguridad con IA")
st.caption("Agente de cámara: YOLO + Gemini + Supabase — cámara sin interrupciones")


# =========================
# ESTADO STREAMLIT
# =========================

if "monitoring" not in st.session_state:
    st.session_state.monitoring = False

if "last_alert_time" not in st.session_state:
    st.session_state.last_alert_time = 0.0

if "last_gemini_check_time" not in st.session_state:
    st.session_state.last_gemini_check_time = 0.0

if "last_event" not in st.session_state:
    st.session_state.last_event = None

if "last_supabase_status" not in st.session_state:
    st.session_state.last_supabase_status = None

# Cola de trabajos para el hilo de background (Gemini + Supabase)
# maxsize=1: si ya hay un trabajo pendiente, se descarta el nuevo para no acumular
if "bg_queue" not in st.session_state:
    st.session_state.bg_queue = queue.Queue(maxsize=1)

# Cola de resultados que el hilo de background escribe y el loop de UI lee
if "result_queue" not in st.session_state:
    st.session_state.result_queue = queue.Queue()

# Referencia al hilo de background para evitar crear múltiples
if "bg_thread" not in st.session_state:
    st.session_state.bg_thread = None

# Bandera para señalizar al hilo que debe terminar
if "bg_stop_event" not in st.session_state:
    st.session_state.bg_stop_event = threading.Event()

# Cola de eventos fallidos pendientes de reenvío a Supabase
# Cada item: dict con el evento completo listo para insert
if "failed_events" not in st.session_state:
    st.session_state.failed_events = []

# Lock para acceso thread-safe a failed_events
if "failed_events_lock" not in st.session_state:
    st.session_state.failed_events_lock = threading.Lock()

# Cola para pedir retry manual desde el UI al worker
if "retry_queue" not in st.session_state:
    st.session_state.retry_queue = queue.Queue()

# Timestamp del último retry automático
if "last_retry_time" not in st.session_state:
    st.session_state.last_retry_time = 0.0

if "last_heartbeat_time" not in st.session_state:
    st.session_state.last_heartbeat_time = 0.0

if "last_frame_ts" not in st.session_state:
    st.session_state.last_frame_ts = 0.0

if "dashboard_cache" not in st.session_state:
    st.session_state.dashboard_cache = None

if "dashboard_last_error" not in st.session_state:
    st.session_state.dashboard_last_error = None


# =========================
# FUNCIONES GENERALES
# =========================

def resolve_path(path_text: str) -> Path:
    path_text = path_text.strip().strip('"').strip("'")
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return APP_DIR / path


def parse_video_source(src: str):
    src = src.strip()
    if src.isdigit():
        return int(src)
    return src


def normalize_class_name(name: str) -> str:
    return (
        str(name)
        .lower()
        .strip()
        .replace("_", " ")
        .replace("-", " ")
    )


def safe_float(value):
    try:
        if value in [None, ""]:
            return None
        return float(value)
    except Exception:
        return None


def build_camera_location(camera_lat: str, camera_lon: str, camera_address: str):
    return {
        "lat": safe_float(camera_lat),
        "lon": safe_float(camera_lon),
        "address": camera_address.strip() if camera_address else None,
    }


def clamp_int(value, min_value: int, max_value: int) -> int:
    try:
        value = int(value)
    except Exception:
        value = min_value
    return max(min_value, min(max_value, value))


def clamp_float(value, min_value: float, max_value: float) -> float:
    try:
        value = float(value)
    except Exception:
        value = min_value
    return max(min_value, min(max_value, value))


def get_model_class_name(model, cls_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return names.get(cls_id, f"class_{cls_id}")
    if isinstance(names, list) and cls_id < len(names):
        return names[cls_id]
    return f"class_{cls_id}"


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


# =========================
# CLASIFICACIÓN DE RIESGO YOLO
# =========================

def classify_detections(class_scores: dict):
    scores = {"arma": 0.0, "persona": 0.0, "vehiculo": 0.0}

    weapon_names = [
        "arma", "weapon", "firearm", "gun", "pistol", "pistola",
        "rifle", "revolver", "knife", "cuchillo", "machete",
        "navaja", "arma blanca", "arma de fuego",
    ]
    person_names = ["person", "persona", "people", "humano"]
    vehicle_names = [
        "car", "carro", "vehicle", "vehiculo", "vehículo",
        "motorcycle", "moto", "motocicleta", "bike",
    ]

    for class_name, score in class_scores.items():
        name = normalize_class_name(class_name)
        if name in weapon_names:
            scores["arma"] = max(scores["arma"], float(score))
        elif name in person_names:
            scores["persona"] = max(scores["persona"], float(score))
        elif name in vehicle_names:
            scores["vehiculo"] = max(scores["vehiculo"], float(score))

    return scores


def get_risk_level(class_scores: dict):
    scores = classify_detections(class_scores)
    arma_score = scores["arma"]
    persona_score = scores["persona"]
    vehiculo_score = scores["vehiculo"]
    max_score = max(scores.values())

    if arma_score >= 0.55:
        return "CRÍTICA", "Arma detectada con alta confianza", arma_score, scores
    if arma_score >= 0.40:
        return "ALTA", "Arma detectada", arma_score, scores
    if arma_score >= 0.25:
        return "MEDIA", "Posible arma detectada", arma_score, scores
    if persona_score >= 0.40 and vehiculo_score >= 0.40:
        return "BAJA", "Persona y vehículo detectados sin arma", max(persona_score, vehiculo_score), scores
    if persona_score >= 0.40:
        return "NORMAL", "Persona detectada sin arma", persona_score, scores
    if vehiculo_score >= 0.40:
        return "NORMAL", "Vehículo detectado sin arma", vehiculo_score, scores
    return "NORMAL", "Sin alerta relevante", max_score, scores


def yolo_risk_to_priority(risk_level: str) -> int:
    mapping = {"NORMAL": 0, "BAJA": 1, "MEDIA": 2, "ALTA": 4, "CRÍTICA": 5}
    return mapping.get(risk_level, 0)


# =========================
# FOTO / SNAPSHOT
# =========================

def frame_to_jpeg_bytes(frame, quality: int = 90) -> bytes:
    success, buffer = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not success:
        raise RuntimeError("No se pudo convertir el frame a JPG.")
    return buffer.tobytes()


def save_snapshot(frame, event_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{event_id}.jpg"
    path = SNAPSHOTS_DIR / filename
    cv2.imwrite(str(path), frame)
    return path


# =========================
# GEMINI
# =========================

@st.cache_resource
def load_gemini_client(api_key: str):
    if not api_key:
        raise RuntimeError("Falta GEMINI_API_KEY o GOOGLE_API_KEY.")
    return genai.Client(api_key=api_key)


def default_gemini_analysis(reason: str, priority: int):
    return {
        "descripcion": reason,
        "prioridad_amenaza": priority,
        "falso_positivo": False,
        "probabilidad_falso_positivo": 0.0,
        "emergencia_detectada": priority >= 2,
        "tipo_emergencia": "arma" if priority >= 2 else "ninguna",
        "objetos_relevantes": [],
        "razones": ["Análisis generado con YOLO porque Gemini no fue usado o falló."],
        "recomendacion_operador": "Revisar manualmente la evidencia antes de escalar el caso."
    }


def analyze_with_gemini(image_bytes: bytes, yolo_context: dict, location: dict):
    client = load_gemini_client(GEMINI_API_KEY)

    schema = {
        "type": "OBJECT",
        "properties": {
            "descripcion": {"type": "STRING"},
            "prioridad_amenaza": {"type": "INTEGER"},
            "falso_positivo": {"type": "BOOLEAN"},
            "probabilidad_falso_positivo": {"type": "NUMBER"},
            "emergencia_detectada": {"type": "BOOLEAN"},
            "tipo_emergencia": {"type": "STRING"},
            "objetos_relevantes": {"type": "ARRAY", "items": {"type": "STRING"}},
            "razones": {"type": "ARRAY", "items": {"type": "STRING"}},
            "recomendacion_operador": {"type": "STRING"}
        },
        "required": [
            "descripcion", "prioridad_amenaza", "falso_positivo",
            "probabilidad_falso_positivo", "emergencia_detectada",
            "tipo_emergencia", "objetos_relevantes", "razones",
            "recomendacion_operador"
        ]
    }

    prompt = f"""
Eres un analista de seguridad para cámaras urbanas.

Analiza la imagen únicamente para evaluar riesgos visibles.
No identifiques rostros, nombres, identidad, raza, género, edad exacta ni placas.
No afirmes delitos como hechos definitivos.
Tu tarea es ayudar a priorizar revisión humana.

Contexto del detector YOLO:
{json.dumps(yolo_context, ensure_ascii=False)}

Ubicación registrada de la cámara:
{json.dumps(location, ensure_ascii=False)}

Devuelve SOLO un JSON válido con estos campos:

- descripcion: descripción breve de lo visible.
- prioridad_amenaza: entero de 0 a 5.
  0 = sin amenaza visible.
  1 = situación normal con presencia de personas/vehículos.
  2 = posible incidente leve o baja certeza.
  3 = situación sospechosa que requiere revisión.
  4 = amenaza alta o arma probable.
  5 = amenaza crítica, arma clara o emergencia grave.
- falso_positivo: true si parece que YOLO pudo confundirse.
- probabilidad_falso_positivo: número de 0.0 a 1.0.
- emergencia_detectada: true si hay señales visuales de emergencia.
- tipo_emergencia: una de estas categorías:
  "ninguna", "arma", "violencia", "accidente", "incendio", "aglomeracion", "persona_en_riesgo", "otro".
- objetos_relevantes: lista corta de objetos relevantes visibles.
- razones: lista corta explicando por qué asignaste esa prioridad.
- recomendacion_operador: acción recomendada para un operador humano.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema
        )
    )

    try:
        data = json.loads(response.text)
    except Exception:
        data = {
            "descripcion": response.text,
            "prioridad_amenaza": yolo_context.get("yolo_priority", 0),
            "falso_positivo": False,
            "probabilidad_falso_positivo": 0.0,
            "emergencia_detectada": yolo_context.get("yolo_priority", 0) >= 2,
            "tipo_emergencia": "otro",
            "objetos_relevantes": [],
            "razones": ["Gemini respondió texto no estructurado."],
            "recomendacion_operador": "Revisar manualmente la evidencia."
        }

    data["prioridad_amenaza"] = clamp_int(data.get("prioridad_amenaza", 0), 0, 5)
    data["probabilidad_falso_positivo"] = clamp_float(
        data.get("probabilidad_falso_positivo", 0.0), 0.0, 1.0
    )
    data["falso_positivo"] = bool(data.get("falso_positivo", False))
    data["emergencia_detectada"] = bool(data.get("emergencia_detectada", False))

    if not isinstance(data.get("objetos_relevantes"), list):
        data["objetos_relevantes"] = []
    if not isinstance(data.get("razones"), list):
        data["razones"] = []

    return data


# =========================
# SUPABASE
# =========================

@st.cache_resource
def load_supabase_client(url: str, key: str) -> Client:
    if not url or not key:
        raise RuntimeError("Faltan SUPABASE_URL y SUPABASE_SERVICE_KEY o SUPABASE_ANON_KEY.")
    return create_client(url, key)


def get_supabase_client() -> Client:
    return load_supabase_client(SUPABASE_URL, SUPABASE_KEY)


def now_iso() -> str:
    """Fecha compatible con timestamptz en Supabase/Postgres."""
    return datetime.now(timezone.utc).isoformat()


def upsert_camera_to_supabase(
    camera_id: str,
    camera_name: str,
    description: str,
    lat: str,
    lon: str,
    address: str,
    zone: str,
    source: str,
    is_active: bool = True,
):
    """
    Complemento para la tabla public.cameras.
    Registra o actualiza la cámara que está enviando eventos.
    """
    supabase = get_supabase_client()
    row = {
        "id": camera_id,
        "name": camera_name or camera_id,
        "description": description or None,
        "lat": safe_float(lat),
        "lon": safe_float(lon),
        "address": address.strip() if address else None,
        "zone": zone.strip() if zone else None,
        "source": str(source),
        "is_active": bool(is_active),
        "last_seen_at": now_iso(),
        "updated_at": now_iso(),
    }

    return supabase.table("cameras").upsert(row, on_conflict="id").execute()


def insert_camera_heartbeat_to_supabase(
    camera_id: str,
    fps: float | None,
    model_loaded: bool,
    gemini_enabled: bool,
    supabase_enabled: bool,
    status: str = "online",
    error_message: str | None = None,
):
    """
    Complemento para public.camera_heartbeats.
    Sirve para que el dashboard sepa si la cámara sigue viva.
    """
    supabase = get_supabase_client()

    heartbeat_row = {
        "camera_id": camera_id,
        "status": status,
        "fps": round(float(fps), 2) if fps is not None else None,
        "model_loaded": bool(model_loaded),
        "gemini_enabled": bool(gemini_enabled),
        "supabase_enabled": bool(supabase_enabled),
        "error_message": error_message,
    }

    response = supabase.table("camera_heartbeats").insert(heartbeat_row).execute()

    # Mantener actualizada la cámara principal también.
    try:
        supabase.table("cameras").update({
            "last_seen_at": now_iso(),
            "updated_at": now_iso(),
            "is_active": status == "online",
        }).eq("id", camera_id).execute()
    except Exception:
        pass

    return response


def fetch_supabase_dashboard(limit: int = 20) -> dict:
    """
    Lee las vistas y tablas creadas en el SQL:
    - security_events_summary
    - latest_camera_heartbeats
    - security_events
    - cameras
    """
    supabase = get_supabase_client()

    data = {
        "summary": [],
        "heartbeats": [],
        "recent_events": [],
        "cameras": [],
    }

    # Las vistas pueden fallar si faltan permisos; por eso se intenta por separado.
    try:
        data["summary"] = (
            supabase.table("security_events_summary")
            .select("*")
            .execute()
            .data
            or []
        )
    except Exception:
        data["summary"] = []

    try:
        data["heartbeats"] = (
            supabase.table("latest_camera_heartbeats")
            .select("*")
            .execute()
            .data
            or []
        )
    except Exception:
        data["heartbeats"] = []

    data["recent_events"] = (
        supabase.table("security_events")
        .select(
            "id, created_at, camera_id, camera_name, risk_level, reason, "
            "confidence, final_priority, false_positive, status, reviewed, "
            "reviewed_at, reviewed_by, confirmed_threat, resolved_at, snapshot_url"
        )
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
        .data
        or []
    )

    try:
        data["cameras"] = (
            supabase.table("cameras")
            .select("*")
            .order("updated_at", desc=True)
            .execute()
            .data
            or []
        )
    except Exception:
        data["cameras"] = []

    return data


def review_event_in_supabase(
    event_id: str,
    reviewer_name: str,
    action: str,
    notes: str,
):
    """
    Complemento para public.event_reviews y campos de revisión en public.security_events.
    Permite que el operador marque una alerta desde el dashboard Streamlit.
    """
    supabase = get_supabase_client()

    action = action.strip()
    reviewer_name = reviewer_name.strip() if reviewer_name else "Operador"
    notes = notes.strip() if notes else ""

    status_map = {
        "revisada": "reviewed",
        "amenaza_confirmada": "confirmed",
        "falso_positivo": "false_positive",
        "resuelta": "resolved",
        "pendiente": "pending",
    }

    new_status = status_map.get(action, "reviewed")
    reviewed_now = now_iso()

    update_row = {
        "reviewed": action != "pendiente",
        "reviewed_at": reviewed_now if action != "pendiente" else None,
        "reviewed_by": reviewer_name if action != "pendiente" else None,
        "operator_notes": notes or None,
        "status": new_status,
    }

    if action == "amenaza_confirmada":
        update_row["confirmed_threat"] = True
        update_row["false_positive"] = False

    if action == "falso_positivo":
        update_row["confirmed_threat"] = False
        update_row["false_positive"] = True

    if action == "resuelta":
        update_row["resolved_at"] = reviewed_now

    if action == "pendiente":
        update_row["confirmed_threat"] = None
        update_row["resolved_at"] = None

    update_response = (
        supabase.table("security_events")
        .update(update_row)
        .eq("id", event_id)
        .execute()
    )

    review_response = (
        supabase.table("event_reviews")
        .insert({
            "event_id": event_id,
            "reviewer_name": reviewer_name,
            "action": action,
            "notes": notes or None,
        })
        .execute()
    )

    return {"update": update_response, "review": review_response}


def upload_snapshot_to_supabase(snapshot_path: Path, camera_id: str, event_id: str):
    supabase = get_supabase_client()
    today = datetime.now().strftime("%Y-%m-%d")
    storage_path = f"{camera_id}/{today}/{event_id}.jpg"

    with open(snapshot_path, "rb") as file:
        supabase.storage.from_(SUPABASE_BUCKET).upload(
            path=storage_path,
            file=file,
            file_options={"content-type": "image/jpeg", "upsert": "true"}
        )

    public_url = supabase.storage.from_(SUPABASE_BUCKET).get_public_url(storage_path)
    return {"bucket": SUPABASE_BUCKET, "path": storage_path, "public_url": public_url}


def insert_event_to_supabase(event: dict):
    supabase = get_supabase_client()
    location = event.get("location", {})
    snapshot = event.get("snapshot", {})

    row = {
        "id": event["event_id"],
        "camera_id": event.get("camera_id"),
        "camera_name": event.get("camera_name"),
        "source": event.get("source"),
        "lat": location.get("lat"),
        "lon": location.get("lon"),
        "address": location.get("address"),
        "risk_level": event.get("risk_level"),
        "reason": event.get("reason"),
        "confidence": event.get("confidence"),
        "final_priority": event.get("final_priority"),
        "false_positive": event.get("false_positive"),
        "detections_count": event.get("detections_count", 0),
        "detections": event.get("details", []),
        "category_scores": event.get("category_scores", {}),
        "gemini_analysis": event.get("gemini_analysis", {}),
        "snapshot_bucket": snapshot.get("bucket"),
        "snapshot_path": snapshot.get("path"),
        "snapshot_url": snapshot.get("public_url"),
        "model_path": event.get("model"),
        "gemini_model": event.get("gemini_model"),
    }

    return supabase.table("security_events").insert(row).execute()


def save_alert_local(event: dict):
    event_to_save = event.copy()
    for key in ["details", "category_scores", "gemini_analysis", "location", "snapshot", "supabase_status"]:
        val = event_to_save.get(key, [] if key == "details" else {})
        event_to_save[key] = json.dumps(val, ensure_ascii=False)

    df_new = pd.DataFrame([event_to_save])

    # Si el archivo existe, verificar que tiene las mismas columnas; si no, regenerarlo
    needs_header = True
    if ALERTS_LOG_PATH.exists():
        try:
            existing = pd.read_csv(ALERTS_LOG_PATH, nrows=1)
            if set(existing.columns) == set(df_new.columns):
                needs_header = False
            else:
                # Columnas distintas → renombrar el viejo y empezar limpio
                backup = ALERTS_LOG_PATH.with_suffix(".bak.csv")
                ALERTS_LOG_PATH.rename(backup)
                needs_header = True
        except Exception:
            # CSV corrupto → renombrar y empezar limpio
            backup = ALERTS_LOG_PATH.with_suffix(".bak.csv")
            try:
                ALERTS_LOG_PATH.rename(backup)
            except Exception:
                ALERTS_LOG_PATH.unlink(missing_ok=True)
            needs_header = True

    df_new.to_csv(
        ALERTS_LOG_PATH,
        mode="a",
        header=needs_header,
        index=False,
        encoding="utf-8",
    )


# =========================
# HILO DE BACKGROUND
# Procesa Gemini + Supabase sin bloquear la cámara
# =========================

# =========================
# RETRY DE SUPABASE
# =========================


def add_failed_event(
    failed_events_ref: list,
    failed_events_lock: threading.Lock,
    event: dict,
    error: Exception | str,
):
    """
    Guarda un evento fallido en la cola evitando duplicados por event_id.
    Esto es importante porque Streamlit puede rerenderizar y el worker puede
    intentar varias veces el mismo evento.
    """
    event_copy = dict(event)
    event_copy["supabase_status"] = {
        "sent": False,
        "reason": str(error),
    }

    event_id = event_copy.get("event_id")

    with failed_events_lock:
        existing_ids = {e.get("event_id") for e in failed_events_ref}
        if event_id not in existing_ids:
            failed_events_ref.append(event_copy)

    return event_copy


def _try_send_event_to_supabase(event: dict) -> dict:
    """
    Intenta subir snapshot e insertar evento en Supabase.
    Devuelve supabase_status dict.
    """
    snapshot_path_str = event.get("local_snapshot_path", "")
    snapshot_path = Path(snapshot_path_str) if snapshot_path_str else None
    event_id = event["event_id"]
    camera_id = event.get("camera_id", "unknown")

    # Si ya tiene snapshot_url, solo reintentamos el insert
    if not event.get("snapshot", {}).get("public_url") and snapshot_path and snapshot_path.exists():
        snapshot_info = upload_snapshot_to_supabase(
            snapshot_path=snapshot_path,
            camera_id=camera_id,
            event_id=event_id,
        )
        event = {**event, "snapshot": snapshot_info}

    insert_event_to_supabase(event)
    return {"sent": True, "reason": "Evento guardado correctamente en Supabase.", "event": event}


def background_worker(
    bg_queue: queue.Queue,
    result_queue: queue.Queue,
    stop_event: threading.Event,
    retry_queue: queue.Queue,
    failed_events_ref: list,
    failed_events_lock: threading.Lock,
):
    """
    Consume trabajos de bg_queue, llama a Gemini y Supabase,
    y pone el evento final en result_queue para que el loop principal lo muestre.
    También reintenta eventos fallidos automáticamente cada SUPABASE_RETRY_SECONDS.
    Corre en un hilo daemon independiente.
    """
    last_retry = 0.0

    while not stop_event.is_set():
        # --- Retry automático cada SUPABASE_RETRY_SECONDS ---
        now = time.time()
        manual_retry = False
        try:
            retry_queue.get_nowait()
            manual_retry = True
        except queue.Empty:
            pass

        if manual_retry or (now - last_retry >= SUPABASE_RETRY_SECONDS):
            last_retry = now
            with failed_events_lock:
                pending = list(failed_events_ref)
                failed_events_ref.clear()

            still_failed = []
            for failed_event in pending:
                try:
                    result = _try_send_event_to_supabase(dict(failed_event))
                    # Éxito: notificar al UI
                    updated_event = {**failed_event, **result.get("event", {}),
                                     "supabase_status": {"sent": True, "reason": "Reenvío exitoso a Supabase."}}
                    try:
                        result_queue.put_nowait(("retry_ok", updated_event))
                    except queue.Full:
                        pass
                except Exception as e:
                    still_failed.append({**failed_event,
                                         "supabase_status": {"sent": False, "reason": str(e)}})

            with failed_events_lock:
                failed_events_ref.extend(still_failed)

        # --- Nuevo trabajo de detección ---
        try:
            job = bg_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        try:
            event_id = job["event_id"]
            frame_bytes = job["raw_image_bytes"]
            yolo_context = job["yolo_context"]
            location = job["location"]
            use_gemini = job["use_gemini"]
            save_to_supabase = job["save_to_supabase"]
            yolo_priority = job["yolo_priority"]
            reason = job["reason"]
            snapshot_path = job["snapshot_path"]
            base_event = job["base_event"]

            # --- Gemini ---
            try:
                if use_gemini and GEMINI_API_KEY:
                    gemini_analysis = analyze_with_gemini(
                        image_bytes=frame_bytes,
                        yolo_context=yolo_context,
                        location=location,
                    )
                else:
                    gemini_analysis = default_gemini_analysis(reason=reason, priority=yolo_priority)
            except Exception as e:
                gemini_analysis = default_gemini_analysis(
                    reason=f"{reason}. Gemini falló: {str(e)}",
                    priority=yolo_priority,
                )

            gemini_priority = int(gemini_analysis.get("prioridad_amenaza", 0))
            false_positive = bool(gemini_analysis.get("falso_positivo", False))

            if false_positive:
                final_priority = min(gemini_priority, yolo_priority, 2)
            else:
                final_priority = max(yolo_priority, gemini_priority)

            yolo_alert = base_event.get("risk_level") in ["CRÍTICA", "ALTA", "MEDIA"]
            should_register = yolo_alert or (
                bool(gemini_analysis.get("emergencia_detectada", False))
                and not false_positive
                and final_priority >= 2
            )

            if not should_register:
                bg_queue.task_done()
                continue

            event = {
                **base_event,
                "gemini_model": GEMINI_MODEL,
                "gemini_analysis": gemini_analysis,
                "final_priority": final_priority,
                "false_positive": false_positive,
                "local_snapshot_path": str(snapshot_path),
            }

            # --- Supabase ---
            supabase_status = {"sent": False, "reason": "Guardado en Supabase desactivado."}

            if save_to_supabase:
                try:
                    result = _try_send_event_to_supabase(dict(event))
                    event = {**event, **result.get("event", {})}
                    supabase_status = {"sent": True, "reason": "Evento guardado correctamente en Supabase."}
                except Exception as e:
                    supabase_status = {"sent": False, "reason": str(e)}
                    event["supabase_status"] = supabase_status

                    # Guardar en cola de fallidos para reintento
                    event = add_failed_event(
                        failed_events_ref=failed_events_ref,
                        failed_events_lock=failed_events_lock,
                        event=event,
                        error=e,
                    )

            event["supabase_status"] = supabase_status

            # --- Guardar local ---
            try:
                save_alert_local(event)
            except Exception:
                pass

            # Publicar resultado para que el loop de UI lo muestre
            try:
                result_queue.put_nowait(("new", event))
            except queue.Full:
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    pass
                result_queue.put_nowait(("new", event))

        except Exception:
            pass
        finally:
            try:
                bg_queue.task_done()
            except Exception:
                pass


def ensure_bg_thread_running():
    """Arranca el hilo de background si no está corriendo."""
    thread = st.session_state.bg_thread
    stop_event = st.session_state.bg_stop_event

    if thread is not None and thread.is_alive():
        return  # ya está corriendo

    # Crear nuevo hilo
    stop_event.clear()
    new_thread = threading.Thread(
        target=background_worker,
        args=(
            st.session_state.bg_queue,
            st.session_state.result_queue,
            stop_event,
            st.session_state.retry_queue,
            st.session_state.failed_events,
            st.session_state.failed_events_lock,
        ),
        daemon=True,
        name="gemini-supabase-worker",
    )
    new_thread.start()
    st.session_state.bg_thread = new_thread


def stop_bg_thread():
    st.session_state.bg_stop_event.set()


def submit_job_to_background(job: dict):
    """
    Intenta encolar un trabajo. Si la cola está llena (ya hay uno pendiente),
    descarta el nuevo para no acumular retrasos.
    """
    try:
        st.session_state.bg_queue.put_nowait(job)
    except queue.Full:
        pass  # hay un trabajo pendiente; este frame puede esperar


def drain_results():
    """Lee todos los resultados listos del hilo de background y actualiza session_state."""
    updated = False
    while True:
        try:
            item = st.session_state.result_queue.get_nowait()
            # item es una tupla (tipo, evento)
            kind, event = item if isinstance(item, tuple) else ("new", item)
            st.session_state.last_event = event
            st.session_state.last_supabase_status = event.get("supabase_status")
            updated = True
        except queue.Empty:
            break
    return updated



# =========================
# DASHBOARD SUPABASE
# =========================

def render_supabase_dashboard(limit: int = 20):
    """
    Panel operativo basado en las tablas/vistas del SQL.
    No reemplaza tu dashboard frontend; sirve para administrar el MVP desde Streamlit.
    """
    if not (SUPABASE_URL and SUPABASE_KEY):
        st.warning("Faltan SUPABASE_URL y SUPABASE_SERVICE_KEY o SUPABASE_ANON_KEY.")
        return

    col_refresh, col_hint = st.columns([1, 3])
    with col_refresh:
        refresh = st.button("🔄 Refrescar Supabase", use_container_width=True)

    if refresh or st.session_state.dashboard_cache is None:
        try:
            st.session_state.dashboard_cache = fetch_supabase_dashboard(limit=limit)
            st.session_state.dashboard_last_error = None
        except Exception as e:
            st.session_state.dashboard_last_error = str(e)

    if st.session_state.dashboard_last_error:
        st.error("No pude leer datos de Supabase.")
        st.code(st.session_state.dashboard_last_error)
        return

    data = st.session_state.dashboard_cache or {}
    summary = data.get("summary", [])
    heartbeats = data.get("heartbeats", [])
    recent_events = data.get("recent_events", [])
    cameras = data.get("cameras", [])

    total_events = 0
    pending_events = 0
    critical_events = 0
    reviewed_events = 0

    for row in summary:
        total_events += int(row.get("total_events") or 0)
        pending_events += int(row.get("pending_events") or 0)
        critical_events += int(row.get("critical_events") or 0)
        reviewed_events += int(row.get("reviewed_events") or 0)

    if not summary:
        total_events = len(recent_events)
        pending_events = sum(1 for e in recent_events if e.get("status") == "pending")
        critical_events = sum(1 for e in recent_events if int(e.get("final_priority") or 0) == 5)
        reviewed_events = sum(1 for e in recent_events if e.get("reviewed"))

    online_cameras = sum(1 for h in heartbeats if h.get("status") == "online")
    total_cameras = len(cameras) if cameras else len({h.get("camera_id") for h in heartbeats if h.get("camera_id")})

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Eventos", total_events)
    kpi2.metric("Pendientes", pending_events)
    kpi3.metric("Críticos", critical_events)
    kpi4.metric("Revisados", reviewed_events)
    kpi5.metric("Cámaras online", f"{online_cameras}/{total_cameras}")

    tab_recent, tab_cameras, tab_summary, tab_review = st.tabs(
        ["🚨 Eventos recientes", "📹 Cámaras", "📊 Resumen", "✅ Revisar alerta"]
    )

    with tab_recent:
        if recent_events:
            df_recent = pd.DataFrame(recent_events)
            preferred_cols = [
                "created_at", "camera_name", "risk_level", "final_priority",
                "status", "reviewed", "false_positive", "confirmed_threat",
                "reason", "snapshot_url", "id",
            ]
            cols = [c for c in preferred_cols if c in df_recent.columns]
            st.dataframe(df_recent[cols], use_container_width=True, hide_index=True)

            selected_snapshot = next(
                (e.get("snapshot_url") for e in recent_events if e.get("snapshot_url")),
                None,
            )
            if selected_snapshot:
                st.caption("Última evidencia disponible:")
                st.image(selected_snapshot, use_container_width=True)
        else:
            st.caption("Aún no hay eventos guardados en Supabase.")

    with tab_cameras:
        if cameras:
            st.write("### Cámaras registradas")
            st.dataframe(pd.DataFrame(cameras), use_container_width=True, hide_index=True)
        else:
            st.caption("No encontré cámaras registradas.")

        if heartbeats:
            st.write("### Último heartbeat por cámara")
            st.dataframe(pd.DataFrame(heartbeats), use_container_width=True, hide_index=True)
        else:
            st.caption("Todavía no hay heartbeats.")

    with tab_summary:
        if summary:
            st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
        else:
            st.caption("La vista security_events_summary no devolvió datos todavía.")

    with tab_review:
        if not recent_events:
            st.caption("No hay eventos para revisar.")
            return

        event_options = {}
        for event in recent_events:
            label = (
                f"{event.get('created_at', '')} | "
                f"{event.get('camera_name') or event.get('camera_id')} | "
                f"P{event.get('final_priority')} | "
                f"{event.get('risk_level')} | "
                f"{event.get('status')}"
            )
            event_options[label] = event.get("id")

        selected_label = st.selectbox(
            "Selecciona la alerta",
            options=list(event_options.keys()),
        )
        selected_event_id = event_options[selected_label]

        reviewer_name = st.text_input("Nombre del operador", value=DEFAULT_REVIEWER_NAME)
        action = st.selectbox(
            "Acción",
            options=[
                "revisada",
                "amenaza_confirmada",
                "falso_positivo",
                "resuelta",
                "pendiente",
            ],
            format_func=lambda x: {
                "revisada": "Marcar como revisada",
                "amenaza_confirmada": "Confirmar amenaza",
                "falso_positivo": "Marcar como falso positivo",
                "resuelta": "Marcar como resuelta",
                "pendiente": "Regresar a pendiente",
            }.get(x, x),
        )
        notes = st.text_area("Notas del operador", placeholder="Ej: Se valida evidencia y se escala al cuadrante.")

        if st.button("💾 Guardar revisión", type="primary", use_container_width=True):
            try:
                review_event_in_supabase(
                    event_id=selected_event_id,
                    reviewer_name=reviewer_name,
                    action=action,
                    notes=notes,
                )
                st.session_state.dashboard_cache = None
                st.success("Revisión guardada en Supabase.")
                st.rerun()
            except Exception as e:
                st.error("No pude guardar la revisión.")
                st.code(str(e))


# =========================
# SIDEBAR
# =========================

with st.sidebar:
    st.header("⚙️ Configuración")

    default_model_path = get_default_model_path()

    model_path_input = st.text_input(
        "Ruta del modelo entrenado",
        value=str(default_model_path),
        help="Usa el archivo best.pt generado por tu entrenamiento"
    )

    source_input = st.text_input(
        "Fuente de video",
        value="0",
        help="Usa 0 para webcam local, una ruta de video o una URL RTSP"
    )

    conf_threshold = st.slider(
        "Confianza mínima del modelo",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Baja a 0.25 si quieres detectar más, sube a 0.45 si hay falsas alarmas."
    )

    imgsz = st.select_slider(
        "Tamaño de imagen",
        options=[320, 416, 512, 640],
        value=512,
        help="Tu modelo fue entrenado con 512, por eso es el valor recomendado."
    )

    alert_cooldown = st.slider(
        "Cooldown de alerta en segundos",
        min_value=2,
        max_value=120,
        value=10,
        step=1
    )

    st.divider()
    st.subheader("📍 Datos de la cámara")

    camera_id_input = st.text_input("ID de cámara", value=DEFAULT_CAMERA_ID)
    camera_name_input = st.text_input("Nombre de cámara", value=DEFAULT_CAMERA_NAME)
    camera_description_input = st.text_area("Descripción", value=DEFAULT_CAMERA_DESCRIPTION, height=80)
    camera_lat_input = st.text_input("Latitud", value=DEFAULT_CAMERA_LAT)
    camera_lon_input = st.text_input("Longitud", value=DEFAULT_CAMERA_LON)
    camera_address_input = st.text_input("Ubicación / dirección", value=DEFAULT_CAMERA_ADDRESS)
    camera_zone_input = st.text_input("Zona / barrio", value=DEFAULT_CAMERA_ZONE)

    st.divider()
    st.subheader("🧠 Gemini")

    use_gemini = st.toggle("Analizar alertas con Gemini", value=True)

    periodic_gemini_enabled = st.toggle(
        "Chequeo periódico de emergencias sin arma",
        value=False,
        help="Consume más API. Sirve para detectar emergencias aunque YOLO no haya visto armas."
    )

    periodic_gemini_seconds = st.slider(
        "Chequeo periódico cada X segundos",
        min_value=10,
        max_value=300,
        value=60,
        step=10
    )

    if use_gemini:
        if GEMINI_API_KEY:
            st.success("Gemini configurado")
        else:
            st.warning("Falta GEMINI_API_KEY")

    st.divider()
    st.subheader("🗄️ Supabase")

    save_to_supabase_enabled = st.toggle("Guardar eventos en Supabase", value=True)

    if SUPABASE_URL and SUPABASE_KEY:
        st.success(f"Supabase configurado ({SUPABASE_KEY_TYPE})")
    else:
        st.warning("Faltan SUPABASE_URL y SUPABASE_SERVICE_KEY o SUPABASE_ANON_KEY")

    st.caption(f"Bucket: {SUPABASE_BUCKET}")

    dashboard_limit = st.slider(
        "Eventos recientes en dashboard",
        min_value=5,
        max_value=100,
        value=20,
        step=5,
    )

    show_supabase_dashboard = st.toggle(
        "Mostrar dashboard Supabase cuando esté detenido",
        value=True,
    )

    if st.button("💾 Registrar/actualizar cámara", use_container_width=True):
        try:
            upsert_camera_to_supabase(
                camera_id=camera_id_input,
                camera_name=camera_name_input,
                description=camera_description_input,
                lat=camera_lat_input,
                lon=camera_lon_input,
                address=camera_address_input,
                zone=camera_zone_input,
                source=source_input,
                is_active=True,
            )
            st.success("Cámara registrada/actualizada.")
        except Exception as e:
            st.error("No pude registrar la cámara.")
            st.code(str(e))

    # --- Retry de fallidos ---
    with st.session_state.failed_events_lock:
        n_failed = len(st.session_state.failed_events)

    if n_failed > 0:
        st.warning(f"⚠️ {n_failed} evento(s) pendiente(s) de reenvío")
    else:
        st.caption("✅ Sin eventos pendientes de reenvío")

    if st.button("🔁 Reintentar cola ahora", use_container_width=True):
        try:
            st.session_state.retry_queue.put_nowait("retry")
            st.toast("Reintento enviado al worker")
        except queue.Full:
            st.toast("Ya hay un reintento pendiente")

    st.caption(f"⏱️ Reintento automático cada {SUPABASE_RETRY_SECONDS}s")

    st.divider()

    col_start, col_stop = st.columns(2)

    with col_start:
        if st.button("▶️ Iniciar", use_container_width=True):
            if save_to_supabase_enabled and SUPABASE_URL and SUPABASE_KEY:
                try:
                    upsert_camera_to_supabase(
                        camera_id=camera_id_input,
                        camera_name=camera_name_input,
                        description=camera_description_input,
                        lat=camera_lat_input,
                        lon=camera_lon_input,
                        address=camera_address_input,
                        zone=camera_zone_input,
                        source=source_input,
                        is_active=True,
                    )
                except Exception as e:
                    st.warning(f"No pude registrar la cámara antes de iniciar: {e}")
            st.session_state.monitoring = True

    with col_stop:
        if st.button("⏹️ Detener", use_container_width=True):
            st.session_state.monitoring = False
            stop_bg_thread()

    st.divider()
    st.write("Estado:")

    if st.session_state.monitoring:
        st.success("Monitoreo activo")
        # Indicador del hilo de background
        thread = st.session_state.bg_thread
        if thread and thread.is_alive():
            st.caption("🔄 Worker IA: activo")
        else:
            st.caption("⚪ Worker IA: en espera")
    else:
        st.info("Monitoreo detenido")


# =========================
# CARGA DEL MODELO
# =========================

model_path = resolve_path(model_path_input)

if not model_path.exists():
    st.error("No encuentro el modelo en esta ruta:")
    st.code(str(model_path))
    st.warning("Revisa que estés usando la ruta correcta al archivo best.pt.")
    st.stop()

try:
    model = load_model(str(model_path))
except Exception as e:
    st.error("No pude cargar el modelo.")
    st.exception(e)
    st.stop()


# =========================
# INTERFAZ PRINCIPAL
# =========================

col_video, col_panel = st.columns([2, 1])

with col_video:
    st.subheader("📹 Monitoreo en vivo")
    video_placeholder = st.empty()

with col_panel:
    st.subheader("📊 Panel de riesgo")
    alert_placeholder = st.empty()
    bars_placeholder = st.empty()
    log_placeholder = st.empty()
    supabase_placeholder = st.empty()
    failed_queue_placeholder = st.empty()

    with st.expander("Clases reales del modelo"):
        st.write(model.names)


# =========================
# LOOP DE MONITOREO
# La cámara nunca se detiene: Gemini y Supabase
# corren en un hilo de background separado.
# =========================

if st.session_state.monitoring:
    # Asegurar que el hilo de background esté corriendo
    ensure_bg_thread_running()

    source = parse_video_source(source_input)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        st.session_state.monitoring = False
        st.error("No pude abrir la cámara, video o fuente RTSP.")
        st.stop()

    try:
        while st.session_state.monitoring:
            ret, frame = cap.read()

            if not ret or frame is None:
                st.warning("No se pudo leer un frame de la cámara o video.")
                break

            # --- YOLO (siempre en el hilo principal, rápido) ---
            try:
                results = model.predict(
                    frame,
                    imgsz=imgsz,
                    conf=conf_threshold,
                    verbose=False
                )[0]
            except Exception as e:
                st.error("Error haciendo la predicción.")
                st.exception(e)
                break

            annotated_bgr = results.plot()

            class_scores = {}
            detections_detail = []
            total_detections = 0

            if results.boxes is not None:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = get_model_class_name(model, cls_id)
                    total_detections += 1
                    class_scores[class_name] = max(class_scores.get(class_name, 0.0), conf)
                    detections_detail.append({"class": class_name, "confidence": round(conf, 4)})

            risk_level, reason, risk_score, category_scores = get_risk_level(class_scores)
            yolo_priority = yolo_risk_to_priority(risk_level)

            # --- Mostrar video (inmediato, sin esperar IA) ---
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            video_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

            # --- Panel de riesgo (inmediato) ---
            with alert_placeholder.container():
                if risk_level == "CRÍTICA":
                    st.error(f"🚨 ALERTA CRÍTICA: {reason} ({risk_score:.0%})")
                elif risk_level == "ALTA":
                    st.warning(f"⚠️ ALERTA ALTA: {reason} ({risk_score:.0%})")
                elif risk_level == "MEDIA":
                    st.info(f"🔎 ALERTA MEDIA: {reason} ({risk_score:.0%})")
                elif risk_level == "BAJA":
                    st.info(f"👀 RIESGO BAJO: {reason} ({risk_score:.0%})")
                else:
                    st.success(f"✅ Estado normal: {reason}")
                st.caption(f"Detecciones en el frame: {total_detections}")

            # --- Barras de confianza (inmediato) ---
            bars_placeholder.empty()
            with bars_placeholder.container():
                st.write("### Salida directa del modelo")
                if class_scores:
                    for class_name, score in sorted(class_scores.items(), key=lambda i: i[1], reverse=True):
                        score = max(0.0, min(1.0, float(score)))
                        st.progress(score, text=f"{class_name}: {score:.0%}")
                else:
                    st.progress(0.0, text="Sin detecciones")

                st.write("### Lectura por categoría")
                for category, score in category_scores.items():
                    score = max(0.0, min(1.0, float(score)))
                    st.progress(score, text=f"{category}: {score:.0%}")

            # --- Heartbeat de cámara hacia Supabase ---
            current_time = time.time()
            previous_frame_ts = st.session_state.last_frame_ts or current_time
            elapsed_frame = max(current_time - previous_frame_ts, 1e-6)
            current_fps = 1.0 / elapsed_frame
            st.session_state.last_frame_ts = current_time

            if (
                save_to_supabase_enabled
                and SUPABASE_URL
                and SUPABASE_KEY
                and current_time - st.session_state.last_heartbeat_time >= HEARTBEAT_INTERVAL_SECONDS
            ):
                try:
                    insert_camera_heartbeat_to_supabase(
                        camera_id=camera_id_input,
                        fps=current_fps,
                        model_loaded=True,
                        gemini_enabled=bool(use_gemini and GEMINI_API_KEY),
                        supabase_enabled=True,
                        status="online",
                        error_message=None,
                    )
                    st.session_state.last_heartbeat_time = current_time
                except Exception as e:
                    st.session_state.last_supabase_status = {
                        "sent": False,
                        "reason": f"Heartbeat falló: {str(e)}",
                    }

            # --- Decidir si encolar trabajo de background ---
            yolo_alert = risk_level in ["CRÍTICA", "ALTA", "MEDIA"]
            cooldown_ready = (current_time - st.session_state.last_alert_time > alert_cooldown)
            periodic_ready = (
                periodic_gemini_enabled
                and current_time - st.session_state.last_gemini_check_time > periodic_gemini_seconds
            )
            should_submit = cooldown_ready and (yolo_alert or periodic_ready)

            if should_submit:
                event_id = str(uuid.uuid4())
                location = build_camera_location(camera_lat_input, camera_lon_input, camera_address_input)

                yolo_context = {
                    "risk_level": risk_level,
                    "reason": reason,
                    "risk_score": round(float(risk_score), 4),
                    "yolo_priority": yolo_priority,
                    "class_scores": class_scores,
                    "category_scores": category_scores,
                    "detections": detections_detail,
                }

                # Guardar snapshot en disco (rápido, local)
                snapshot_path = save_snapshot(frame=annotated_bgr, event_id=event_id)

                # Capturar bytes del frame raw para Gemini
                try:
                    raw_image_bytes = frame_to_jpeg_bytes(frame)
                except Exception:
                    raw_image_bytes = b""

                base_event = {
                    "event_id": event_id,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "camera_id": camera_id_input,
                    "camera_name": camera_name_input,
                    "source": str(source_input),
                    "location": location,
                    "risk_level": risk_level,
                    "reason": reason,
                    "confidence": round(float(risk_score), 4),
                    "model": str(model_path),
                    "detections_count": total_detections,
                    "details": detections_detail,
                    "category_scores": category_scores,
                }

                job = {
                    "event_id": event_id,
                    "raw_image_bytes": raw_image_bytes,
                    "yolo_context": yolo_context,
                    "location": location,
                    "use_gemini": use_gemini,
                    "save_to_supabase": save_to_supabase_enabled,
                    "yolo_priority": yolo_priority,
                    "reason": reason,
                    "snapshot_path": snapshot_path,
                    "base_event": base_event,
                }

                # Enviar al hilo de background (no bloquea)
                submit_job_to_background(job)

                # Actualizar tiempos de cooldown
                st.session_state.last_alert_time = current_time
                if periodic_ready:
                    st.session_state.last_gemini_check_time = current_time

            # --- Leer resultados listos del background (no bloquea) ---
            drain_results()

            # --- Mostrar último evento registrado ---
            with log_placeholder.container():
                st.write("### Última alerta registrada")
                if st.session_state.last_event:
                    st.json(st.session_state.last_event)
                else:
                    st.caption("Aún no hay alertas.")

            with supabase_placeholder.container():
                st.write("### Estado Supabase")
                if st.session_state.last_supabase_status:
                    if st.session_state.last_supabase_status.get("sent"):
                        st.success(st.session_state.last_supabase_status.get("reason"))
                    else:
                        st.warning(st.session_state.last_supabase_status.get("reason"))
                else:
                    st.caption("Aún no se ha guardado ningún evento.")

            with failed_queue_placeholder.container():
                st.write("### Cola de reenvío")

                with st.session_state.failed_events_lock:
                    n_failed_live = len(st.session_state.failed_events)

                if n_failed_live > 0:
                    st.warning(f"⚠️ {n_failed_live} evento(s) pendiente(s) de reenvío a Supabase")
                    st.caption(
                        "Cuando arregles RLS o la key de Supabase, "
                        "el worker los reintentará automáticamente."
                    )

                    if st.button("🔁 Reintentar ahora desde el panel", key="retry_live_panel"):
                        try:
                            st.session_state.retry_queue.put_nowait("retry")
                            st.toast("Reintento enviado al worker")
                        except queue.Full:
                            st.toast("Ya hay un reintento pendiente")
                else:
                    st.caption("✅ No hay eventos pendientes en la cola.")

            # Pausa mínima para no saturar CPU (≈30 fps máx)
            time.sleep(0.03)

    finally:
        cap.release()

else:
    video_placeholder.info("Activa el monitoreo desde la barra lateral.")
    alert_placeholder.success("✅ Sistema listo")
    bars_placeholder.progress(0.0, text="Sin monitoreo activo")

    if show_supabase_dashboard:
        st.divider()
        st.subheader("🗄️ Dashboard operativo desde Supabase")
        render_supabase_dashboard(limit=dashboard_limit)

    if ALERTS_LOG_PATH.exists():
        with log_placeholder.container():
            st.write("### Historial reciente de alertas")
            try:
                alerts_df = pd.read_csv(ALERTS_LOG_PATH, on_bad_lines="skip")
                if alerts_df.empty:
                    st.caption("El archivo de alertas está vacío.")
                else:
                    st.dataframe(alerts_df.tail(10), use_container_width=True)
            except Exception as csv_err:
                st.warning(f"No pude leer el archivo de alertas: {csv_err}")
                if st.button("🗑️ Borrar CSV corrupto y empezar limpio"):
                    ALERTS_LOG_PATH.unlink(missing_ok=True)
                    st.rerun()