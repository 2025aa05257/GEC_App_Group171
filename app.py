"""
Layer 2 - Python Flask backend for the Grammar Error Detection & Correction app.

Endpoints
  GET  /            -> frontend (static/index.html)
  GET  /health      -> service status and which models are loaded
  GET  /engines     -> list of available correction engines
  POST /correct     -> {"text": "...", "engine": "hybrid"}  ->  JSON results

Run:  python app.py      (then open http://127.0.0.1:5000)
"""
import logging
import os

from flask import Flask, jsonify, request, send_from_directory

from gec import models
from gec.pipeline import ENGINES, GECPipeline, InputError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gec-app")

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["JSON_SORT_KEYS"] = False
app.json.sort_keys = False

pipeline = GECPipeline()

ENGINE_INFO = {
    "hybrid": "Hybrid: T5 model + spaCy rules + over-correction guard (recommended)",
    "t5": "T5 pretrained model only (no guard)",
    "hybrid_noguard": "T5 model + rules, every edit accepted (no guard)",
    "rules": "Rule-based detector only (spaCy dependency rules)",
    "languagetool": "LanguageTool (rule-based baseline)",
}


@app.after_request
def add_cors(resp):
    # allow the frontend to be opened from another origin during development
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    dev = getattr(models._instances.get("t5"), "device", None)
    return jsonify({"status": "ok", "device": dev, "loaded_models": sorted(models._instances.keys()),
                    "gec_model": models.GEC_MODEL, "lm_model": models.LM_MODEL})


@app.get("/engines")
def engines():
    return jsonify({"default": "hybrid", "engines": [{"id": e, "description": ENGINE_INFO[e]} for e in ENGINES]})


@app.route("/correct", methods=["POST", "OPTIONS"])
def correct():
    if request.method == "OPTIONS":
        return ("", 204)
    if not request.is_json:
        return jsonify({"error": "Request body must be JSON with Content-Type: application/json."}), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return jsonify({"error": "JSON body must contain a 'text' field."}), 400
    engine = payload.get("engine", "hybrid")
    try:
        result = pipeline.run(payload["text"], engine)
    except InputError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:          # model failure etc.
        log.exception("correction failed")
        return jsonify({"error": f"Internal error while correcting text: {exc}"}), 500
    log.info("engine=%s sentences=%d errors=%d %dms", engine, result["num_sentences"],
             result["num_sentences_with_errors"], result["processing_ms"])
    return jsonify(result)


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found. Use POST /correct."}), 404


@app.errorhandler(405)
def bad_method(_):
    return jsonify({"error": "Method not allowed. /correct accepts POST only."}), 405


if __name__ == "__main__":
    if os.environ.get("PRELOAD", "1") == "1":
        log.info("Pre-loading models (first run downloads them from Hugging Face)...")
        models.get("t5"), models.get("lm")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
