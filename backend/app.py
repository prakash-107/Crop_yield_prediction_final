"""
Kanniyakumari Rice Yield Prediction System
Flask Backend — Authentication + ML Prediction API + SQLite DB
"""

import os
import json
import sqlite3
import hashlib
import secrets
from datetime import datetime
from functools import wraps
from itsdangerous import URLSafeSerializer, BadSignature

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, session, send_from_directory
try:
    from flask_cors import CORS
    HAS_CORS = True
except ImportError:
    HAS_CORS = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_PATH   = os.path.join(BASE_DIR, "kk_yield.db")
STATIC_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))
if HAS_CORS:
    CORS(app, resources={r"/api/*": {"origins": "*", "allow_headers": ["Content-Type", "Authorization"]}})

serializer = URLSafeSerializer(app.secret_key)

# ─── Load ML artefacts ──────────────────────────────────────────────────────
print("[ML] Loading ML models...")
model    = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
    meta = json.load(f)
print(f"   Best model: {meta['best_model_name']} (R²={meta['best_model_r2']})")

FEATURE_NAMES = meta["feature_names"]
USES_SCALER   = meta["best_model_uses_scaler"]

# ─── Pull RMSE for best model from metadata (if available) ──────────────────
def get_best_model_rmse():
    """Extract RMSE of the best model from metadata.json"""
    try:
        scores = meta.get("all_model_scores", {})
        best   = meta.get("best_model_name", "")
        if best in scores and "rmse" in scores[best]:
            return scores[best]["rmse"]
    except Exception:
        pass
    return None

BEST_MODEL_RMSE = get_best_model_rmse()

# ─── SQLite helpers ──────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            fname       TEXT NOT NULL,
            lname       TEXT NOT NULL,
            phone       TEXT UNIQUE NOT NULL,
            password    TEXT NOT NULL,
            village     TEXT NOT NULL,
            role        TEXT DEFAULT 'farmer',
            created_at  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            year            INTEGER,
            season          TEXT,
            variety         TEXT,
            village         TEXT,
            soil_type       TEXT,
            rainfall_mm     REAL,
            temperature_c   REAL,
            nitrogen_kg_ha  REAL,
            phosphorus_kg_ha REAL,
            potassium_kg_ha  REAL,
            pesticide_kg_ha  REAL,
            organic_matter_pct REAL,
            pest_pressure    REAL,
            irrigation_method TEXT,
            transplant_method TEXT,
            prev_crop        TEXT,
            area_ha          REAL,
            crop_age_days    INTEGER,
            yield_kg_ha      REAL,
            total_yield_kg   REAL,
            rating           TEXT,
            model_used       TEXT,
            created_at       TEXT DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
    """)
    # Seed admin + demo farmer if not exists
    cur.execute("SELECT COUNT(*) FROM users WHERE role='admin'")
    if cur.fetchone()[0] == 0:
        cur.execute("""
            INSERT INTO users (fname,lname,phone,password,village,role)
            VALUES (?,?,?,?,?,?)
        """, ("Admin", "KK", "0000000000", hash_pw("admin@kk"), "Nagercoil", "admin"))
    cur.execute("SELECT COUNT(*) FROM users WHERE phone='9876543210'")
    if cur.fetchone()[0] == 0:
        cur.execute("""
            INSERT INTO users (fname,lname,phone,password,village,role)
            VALUES (?,?,?,?,?,?)
        """, ("Rajan", "Muthusamy", "9876543210", hash_pw("farmer123"), "Thuckalay", "farmer"))
        cur.execute("""
            INSERT INTO users (fname,lname,phone,password,village,role)
            VALUES (?,?,?,?,?,?)
        """, ("Selvam", "Arumugam", "9865432100", hash_pw("farmer123"), "Colachel", "farmer"))
    conn.commit()
    conn.close()

# Auto-initialize database on startup
init_db()

def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

# ─── Auth token helpers & decorators ──────────────────────────────────────────
def get_current_user_from_request():
    # 1. Check Authorization header
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
        try:
            data = serializer.loads(token)
            return data.get("user_id"), data.get("role")
        except BadSignature:
            return None, None
    # 2. Fallback to session cookies
    return session.get("user_id"), session.get("role")

def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        user_id, role = get_current_user_from_request()
        if not user_id:
            return jsonify({"error": "Unauthorized"}), 401
        session["user_id"] = user_id
        session["role"] = role
        return f(*args, **kwargs)
    return wrapper

def admin_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        user_id, role = get_current_user_from_request()
        if not user_id or role != "admin":
            return jsonify({"error": "Admin access required"}), 403
        session["user_id"] = user_id
        session["role"] = role
        return f(*args, **kwargs)
    return wrapper

# ─── ML Inference ────────────────────────────────────────────────────────────
SEASON_DATA = {
    "Kuruvai": {"opt_rain": (200, 400), "opt_temp": (27, 33)},
    "Samba":   {"opt_rain": (350, 600), "opt_temp": (25, 31)},
    "Navarai": {"opt_rain": (150, 350), "opt_temp": (24, 30)},
}

def encode_feature(col, value):
    """Safe label encode — if unseen, use index 0"""
    le = encoders.get(col)
    if le is None:
        return 0
    classes = list(le.classes_)
    if value in classes:
        return classes.index(value)
    return 0

def build_feature_vector(d: dict) -> np.ndarray:
    """Build the 21-feature vector for ML model"""
    rainfall    = float(d.get("rainfall_mm", 300))
    temperature = float(d.get("temperature_c", 29))
    nitrogen    = float(d.get("nitrogen_kg_ha", 100))
    phosphorus  = float(d.get("phosphorus_kg_ha", 50))
    potassium   = float(d.get("potassium_kg_ha", 50))

    feat = {
        "year":                   int(d.get("year", datetime.now().year)),
        "rainfall_mm":            rainfall,
        "temperature_c":          temperature,
        "nitrogen_kg_ha":         nitrogen,
        "phosphorus_kg_ha":       phosphorus,
        "potassium_kg_ha":        potassium,
        "pesticide_kg_ha":        float(d.get("pesticide_kg_ha", 3.5)),
        "organic_matter_pct":     float(d.get("organic_matter_pct", 1.5)),
        "pest_pressure":          float(d.get("pest_pressure", 2.5)),
        "area_ha":                float(d.get("area_ha", 1.0)),
        "crop_age_days":          int(d.get("crop_age_days", 120)),
        "season_enc":             encode_feature("season",           d.get("season",           "Kuruvai")),
        "variety_enc":            encode_feature("variety",          d.get("variety",           "ADT 36")),
        "soil_type_enc":          encode_feature("soil_type",        d.get("soil_type",         "Clay Loam")),
        "irrigation_method_enc":  encode_feature("irrigation_method",d.get("irrigation_method", "Flood (AWD)")),
        "transplant_method_enc":  encode_feature("transplant_method",d.get("transplant_method", "Manual")),
        "prev_crop_enc":          encode_feature("prev_crop",        d.get("prev_crop",         "Fallow")),
        "temp_squared":           temperature ** 2,
        "rain_temp_interaction":  rainfall * temperature,
        "npk_total":              nitrogen + phosphorus + potassium,
        "rain_per_temp":          rainfall / (temperature + 1),
    }
    return np.array([feat[f] for f in FEATURE_NAMES]).reshape(1, -1)


def get_rating(yield_val):
    if yield_val >= 5500:  return "Excellent"
    if yield_val >= 4200:  return "Good"
    if yield_val >= 3000:  return "Average"
    if yield_val >= 1800:  return "Below Average"
    return "Poor"


def generate_tips(d, yield_val):
    tips = []
    season     = d.get("season", "Kuruvai")
    s          = SEASON_DATA.get(season, SEASON_DATA["Kuruvai"])
    rainfall   = float(d.get("rainfall_mm", 300))
    temperature= float(d.get("temperature_c", 29))
    nitrogen   = float(d.get("nitrogen_kg_ha", 100))
    pest       = float(d.get("pest_pressure", 2))
    soil       = d.get("soil_type", "")
    om         = float(d.get("organic_matter_pct", 1.5))
    irrigation = d.get("irrigation_method", "")
    prev       = d.get("prev_crop", "")
    transplant = d.get("transplant_method", "")

    if rainfall < s["opt_rain"][0]:
        tips.append({"icon": "💧", "text": f"Rainfall below optimal ({s['opt_rain'][0]}–{s['opt_rain'][1]} mm). Supplement with irrigation."})
    if rainfall > s["opt_rain"][1]:
        tips.append({"icon": "🌊", "text": "Excess rainfall risk. Ensure drainage channels to prevent waterlogging."})
    if temperature > s["opt_temp"][1]:
        tips.append({"icon": "🌡️", "text": f"High temperature (>{s['opt_temp'][1]}°C) causes spikelet sterility. Early morning irrigation helps."})
    if nitrogen < 80:
        tips.append({"icon": "🌿", "text": "Low nitrogen. Apply split doses: basal + 30 DAS + 55 DAS. Recommended 100–120 kg N/ha."})
    if nitrogen > 150:
        tips.append({"icon": "⚠️", "text": "Excess nitrogen increases lodging and pest risk. Keep N under 150 kg/ha."})
    if pest >= 6:
        tips.append({"icon": "🪲", "text": "High pest pressure. Install pheromone traps. Watch stem borer (Kuruvai) and BPH (Samba)."})
    if "saline" in soil.lower() or "coastal" in soil.lower():
        tips.append({"icon": "🧂", "text": "Saline coastal soil: use TRY 1–5 varieties. Apply gypsum and maintain drainage."})
    if "laterite" in soil.lower():
        tips.append({"icon": "🪨", "text": "Red laterite soil: apply lime @ 1 t/ha to correct pH. ADT varieties perform well."})
    if prev == "Rice":
        tips.append({"icon": "🔄", "text": "Continuous rice cropping depletes soil. Rotate with pulses or allow fallow."})
    if om < 1.0:
        tips.append({"icon": "🌱", "text": "Very low organic matter. Apply compost or 5–10 t/ha FYM before puddling."})
    if irrigation == "Rainfed":
        tips.append({"icon": "🌦️", "text": "Rainfed: monitor NE monsoon forecasts, maintain bunds at 15–20 cm."})
    if transplant == "SRI":
        tips.append({"icon": "🌾", "text": "SRI method: use single seedling, 25×25 cm spacing, intermittent irrigation."})
    if not tips:
        tips.append({"icon": "✅", "text": "Field conditions are well-balanced. Maintain current practices and monitor seasonal pests."})
    return tips

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if os.path.exists(os.path.join(STATIC_DIR, "index.html")):
        return send_from_directory(STATIC_DIR, "index.html")
    return jsonify({
        "status": "online",
        "message": "Kanniyakumari Crop Yield Prediction API is running."
    })

# ─── AUTH ────────────────────────────────────────────────────────────────────

@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json() or {}
    phone    = data.get("phone", "").strip()
    password = data.get("password", "")
    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE phone=? AND password=?",
        (phone, hash_pw(password))
    ).fetchone()
    conn.close()
    if not user:
        return jsonify({"error": "Invalid credentials"}), 401
    session["user_id"] = user["id"]
    session["role"]    = user["role"]
    token = serializer.dumps({"user_id": user["id"], "role": user["role"]})
    return jsonify({
        "id":      user["id"],
        "fname":   user["fname"],
        "lname":   user["lname"],
        "village": user["village"],
        "role":    user["role"],
        "token":   token
    })

@app.route("/api/register", methods=["POST"])
def register():
    data     = request.json
    fname    = data.get("fname", "").strip()
    lname    = data.get("lname", "").strip()
    phone    = data.get("phone", "").strip()
    village  = data.get("village", "").strip()
    password = data.get("password", "")
    if not all([fname, phone, village, password]):
        return jsonify({"error": "All fields required"}), 400
    if len(phone) != 10 or not phone.isdigit():
        return jsonify({"error": "Invalid mobile number"}), 400
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (fname,lname,phone,password,village,role) VALUES (?,?,?,?,?,?)",
            (fname, lname, phone, hash_pw(password), village, "farmer")
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "Mobile number already registered"}), 409
    conn.close()
    return jsonify({"message": "Registration successful"})

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Logged out"})

@app.route("/api/me")
@login_required
def me():
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
    conn.close()
    return jsonify({"id": user["id"], "fname": user["fname"], "lname": user["lname"],
                    "village": user["village"], "role": user["role"]})

# ─── PREDICTION ──────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
@login_required
def predict():
    d = request.json
    X = build_feature_vector(d)
    if USES_SCALER:
        X = scaler.transform(X)

    y_pred = float(model.predict(X)[0])
    y_pred = max(500, round(y_pred))
    area   = float(d.get("area_ha", 1.0))
    total  = round(y_pred * area)
    rating = get_rating(y_pred)
    tips   = generate_tips(d, y_pred)

    # ── Area conversions (stored as HA, computed here for response) ──
    area_acre = round(area * 2.47105, 4)
    area_cent = round(area * 247.105, 2)

    # Save to DB
    conn = get_db()
    conn.execute("""
        INSERT INTO predictions
        (user_id,year,season,variety,village,soil_type,rainfall_mm,temperature_c,
         nitrogen_kg_ha,phosphorus_kg_ha,potassium_kg_ha,pesticide_kg_ha,
         organic_matter_pct,pest_pressure,irrigation_method,transplant_method,
         prev_crop,area_ha,crop_age_days,yield_kg_ha,total_yield_kg,rating,model_used)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        session["user_id"],
        d.get("year", datetime.now().year),
        d.get("season"), d.get("variety"), d.get("village", ""),
        d.get("soil_type"), d.get("rainfall_mm"), d.get("temperature_c"),
        d.get("nitrogen_kg_ha"), d.get("phosphorus_kg_ha"), d.get("potassium_kg_ha"),
        d.get("pesticide_kg_ha"), d.get("organic_matter_pct"), d.get("pest_pressure"),
        d.get("irrigation_method"), d.get("transplant_method"), d.get("prev_crop"),
        area, d.get("crop_age_days"), y_pred, total, rating,
        meta["best_model_name"]
    ))
    conn.commit()
    conn.close()

    return jsonify({
        "yield_per_ha": y_pred,
        "total_yield":  total,
        "bags_65kg":    round(total / 65),
        "rating":       rating,
        "model":        meta["best_model_name"],
        "r2_score":     meta["best_model_r2"],
        "rmse":         BEST_MODEL_RMSE,          # ← NEW: RMSE for accuracy panel
        "area_ha":      area,                      # ← NEW: echo back all 3 units
        "area_acre":    area_acre,
        "area_cent":    area_cent,
        "tips":         tips,
    })

# ─── HISTORY (farmer's own) ──────────────────────────────────────────────────

@app.route("/api/history")
@login_required
def history():
    conn = get_db()
    rows = conn.execute("""
        SELECT id,year,season,variety,area_ha,yield_kg_ha,total_yield_kg,rating,created_at
        FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 50
    """, (session["user_id"],)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

# ─── ADMIN ENDPOINTS ─────────────────────────────────────────────────────────

@app.route("/api/admin/stats")
@admin_required
def admin_stats():
    conn = get_db()
    farmer_count = conn.execute("SELECT COUNT(*) FROM users WHERE role='farmer'").fetchone()[0]
    pred_count   = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    avg_yield    = conn.execute("SELECT AVG(yield_kg_ha) FROM predictions").fetchone()[0]
    villages     = conn.execute("SELECT COUNT(DISTINCT village) FROM users WHERE role='farmer'").fetchone()[0]
    conn.close()
    return jsonify({
        "farmers":     farmer_count,
        "predictions": pred_count,
        "avg_yield":   round(avg_yield) if avg_yield else 0,
        "villages":    villages,
    })

@app.route("/api/admin/farmers")
@admin_required
def admin_farmers():
    conn = get_db()
    rows = conn.execute("""
        SELECT u.id, u.fname, u.lname, u.phone, u.village, u.created_at,
               COUNT(p.id) as pred_count
        FROM users u LEFT JOIN predictions p ON p.user_id=u.id
        WHERE u.role='farmer'
        GROUP BY u.id
        ORDER BY u.created_at DESC
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/admin/farmers", methods=["POST"])
@admin_required
def admin_add_farmer():
    d        = request.json
    fname    = d.get("fname", "").strip()
    lname    = d.get("lname", "").strip()
    phone    = d.get("phone", "").strip()
    village  = d.get("village", "").strip()
    password = d.get("password", "")
    if not all([fname, phone, village, password]):
        return jsonify({"error": "All fields required"}), 400
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (fname,lname,phone,password,village,role) VALUES (?,?,?,?,?,?)",
            (fname, lname, phone, hash_pw(password), village, "farmer")
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "Phone already exists"}), 409
    conn.close()
    return jsonify({"message": "Farmer added"})

@app.route("/api/admin/farmers/<int:fid>", methods=["DELETE"])
@admin_required
def admin_delete_farmer(fid):
    conn = get_db()
    conn.execute("DELETE FROM users WHERE id=? AND role='farmer'", (fid,))
    conn.execute("DELETE FROM predictions WHERE user_id=?", (fid,))
    conn.commit()
    conn.close()
    return jsonify({"message": "Farmer removed"})

@app.route("/api/admin/predictions/<int:pid>", methods=["DELETE"])
@admin_required
def admin_delete_prediction(pid):
    conn = get_db()
    conn.execute("DELETE FROM predictions WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    return jsonify({"message": "Prediction deleted"})

@app.route("/api/admin/predictions")
@admin_required
def admin_predictions():
    conn = get_db()
    rows = conn.execute("""
        SELECT p.*, u.fname||' '||u.lname as farmer_name, u.village as farmer_village
        FROM predictions p JOIN users u ON u.id=p.user_id
        ORDER BY p.created_at DESC LIMIT 200
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/admin/models")
@admin_required
def admin_models():
    return jsonify(meta)

# ─── HELPERS ─────────────────────────────────────────────────────────────────

@app.route("/api/varieties")
def get_varieties():
    return jsonify(meta["encoder_classes"].get("variety", []))

@app.route("/api/metadata")
def get_metadata():
    return jsonify({
        "varieties": meta["encoder_classes"].get("variety", []),
        "seasons":   meta["encoder_classes"].get("season", []),
        "soils":     meta["encoder_classes"].get("soil_type", []),
        "model":     meta["best_model_name"],
        "r2":        meta["best_model_r2"],
        "rmse":      BEST_MODEL_RMSE,   # ← NEW: RMSE exposed to frontend
    })

# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 5000))
    print("\n* Kanniyakumari Rice Yield Prediction Server")
    print(f"   URL: http://0.0.0.0:{port}")
    print("   Admin login:  0000000000 / admin@kk")
    print("   Farmer demo:  9876543210 / farmer123")
    print("   Press CTRL+C to stop\n")
    app.run(host="0.0.0.0", port=port, debug=True)