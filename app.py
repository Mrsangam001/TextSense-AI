"""Local Flask interface for the IMDb LSTM. TensorFlow loads on first inference."""
import csv
import io
import json
import math
import sqlite3
import threading
from pathlib import Path
from time import perf_counter

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, ServiceUnavailable

import database
from preprocessing import VOCAB_FILE, digest, load_vectorizer, normalized_batch

ROOT = Path(__file__).resolve().parent
MAX_TEXT = 5000
MAX_FILE = 1024 * 1024
PAGES = {"home": "Home", "dashboard": "Dashboard", "classifier": "Text classifier",
         "batch": "Batch analysis", "history": "Prediction history", "performance": "Model performance"}


def checked_text(value, prefix=""):
    if not isinstance(value, str) or not value.strip():
        raise BadRequest(prefix + "Enter some review text.")
    text = value.strip()
    if len(text) > MAX_TEXT:
        raise BadRequest(prefix + "Reviews may contain up to 5,000 characters.")
    if "\x00" in text or any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise BadRequest(prefix + "Review contains invalid text characters.")
    return text


def csv_texts(upload):
    if upload is None or not (upload.filename or "").lower().endswith(".csv"):
        raise BadRequest("Choose a UTF-8 .csv file.")
    raw = upload.stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise RequestEntityTooLarge("The CSV exceeds 1 MiB.")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        headers = [name.strip().lower() for name in next(reader, [])]
        if "text" not in headers or "" in headers or len(set(headers)) != len(headers):
            raise BadRequest("Use unique, nonempty headers including a text column.")
        column = headers.index("text")
        texts = []
        for row in reader:
            if not row:
                continue
            if len(texts) == 200:
                raise BadRequest("Upload at most 200 data rows.")
            prefix = f"Data row {len(texts) + 1}: "
            if len(row) != len(headers):
                raise BadRequest(prefix + "Column count differs from header.")
            texts.append(checked_text(row[column], prefix))
    except (UnicodeError, csv.Error) as exc:
        raise BadRequest("Invalid CSV. Check UTF-8 encoding and quoted fields.") from exc
    if not texts:
        raise BadRequest("The CSV has no data rows.")
    return texts


class Predictor:
    def __init__(self, path):
        self.path = path
        self.model = None
        self.vocab_path = path.with_name(VOCAB_FILE)
        self.vectorizer = None
        self.lock = threading.Lock()

    def scores(self, texts):
        with self.lock:
            if self.model is None:
                if not (self.path.is_file() and self.vocab_path.is_file()):
                    raise ServiceUnavailable("Train the model with python train_model.py --quick first.")
                try:
                    import tensorflow as tf
                    model_hash = digest(self.path)
                    vectorizer = load_vectorizer(self.vocab_path, model_hash)
                    model = tf.keras.models.load_model(self.path, compile=False)
                    if digest(self.path) != model_hash:
                        raise ValueError("Model changed during loading. Retry the request.")
                    self.model, self.vectorizer = model, vectorizer
                except Exception as exc:
                    raise ServiceUnavailable("Could not load the model and its matching vocabulary.json.") from exc
            start = perf_counter()
            values = []
            for offset in range(0, len(texts), 32):
                token_ids = self.vectorizer(normalized_batch(texts[offset:offset + 32]))
                values.extend(self.model(token_ids, training=False).numpy().ravel().tolist())
            elapsed = 1000 * (perf_counter() - start)
        return values, elapsed


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_mapping(DATABASE=ROOT / "data" / "predictions.sqlite3",
                            MODEL_PATH=ROOT / "models" / "sentiment_model.keras",
                            METRICS_DIR=ROOT / "metrics", MAX_CONTENT_LENGTH=MAX_FILE + 64 * 1024)
    app.config.update(config or {})
    model_path = Path(app.config["MODEL_PATH"])
    db_path = Path(app.config["DATABASE"])
    predictor = Predictor(model_path)
    database.initialize(db_path)

    def page():
        name = request.endpoint
        return render_template(("index" if name == "home" else name) + ".html",
                               title=PAGES[name], page=name,
                               model_available=model_path.is_file() and predictor.vocab_path.is_file(),
                               chart_available=(ROOT / "static/js/chart.umd.min.js").is_file())

    for name in PAGES:
        app.add_url_rule("/" if name == "home" else "/" + name, name, page)

    def save_predictions(texts):
        scores, elapsed = predictor.scores(texts)
        if len(scores) != len(texts) or not all(math.isfinite(p) and 0 <= p <= 1 for p in scores):
            raise ServiceUnavailable("The model returned invalid probabilities.")
        rows = []
        for text, positive in zip(texts, scores):
            label = "Positive" if positive >= 0.5 else "Negative"
            rows.append({"text": text, "label": label, "confidence": max(positive, 1 - positive),
                         "probabilities": {"positive": positive, "negative": 1 - positive},
                         "inference_ms": elapsed / len(texts)})
        database.save(db_path, rows)
        return rows

    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True)
        text = checked_text(body.get("text") if isinstance(body, dict) else None)
        return jsonify(save_predictions([text])[0])

    @app.post("/api/batch")
    def batch_api():
        return jsonify(results=save_predictions(csv_texts(request.files.get("file"))))

    @app.get("/api/history")
    def history_api():
        term = request.args.get("q", "").strip()
        label = request.args.get("sentiment", "")
        page = request.args.get("page", 1, type=int)
        if page is None or not 1 <= page <= 10000000 or len(term) > 200 or label not in ("", "Positive", "Negative"):
            raise BadRequest("Invalid history filter or page.")
        return jsonify(database.history(db_path, term, label, page))

    @app.delete("/api/history/<int:record_id>")
    def delete_record(record_id):
        if record_id > 2**63 - 1 or not database.delete(db_path, record_id):
            return jsonify(error="Record no longer exists."), 404
        return jsonify(deleted=True)

    @app.get("/api/stats")
    def stats():
        return jsonify(database.stats(db_path))

    @app.get("/api/metrics")
    def metrics():
        if not model_path.is_file():
            return jsonify(available=False, message="Train the model to see its measured performance.")
        directory = Path(app.config["METRICS_DIR"])
        try:
            evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            if not (evaluation["model_sha256"] == history["model_sha256"] == digest(model_path)):
                raise ValueError("Reports belong to another run.")
            return jsonify(available=True, evaluation=evaluation, history=history["epochs"])
        except (OSError, ValueError, KeyError, TypeError):
            return jsonify(available=False, message="A matching training report is unavailable. Run training again.")

    @app.errorhandler(BadRequest)
    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(ServiceUnavailable)
    def api_error(error):
        return jsonify(error=error.description), error.code

    @app.errorhandler(sqlite3.Error)
    def storage_error(error):
        app.logger.exception("SQLite operation failed")
        return jsonify(error="History storage is unavailable. Check disk space and folder permissions."), 503

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
