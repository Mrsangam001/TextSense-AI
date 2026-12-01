"""Run with python -m unittest discover -s tests -v. All writes use temporary folders."""
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import Predictor, create_app
from preprocessing import (SEQUENCE_LENGTH, VOCAB_FILE, digest, load_vectorizer,
                           make_vectorizer, normalized_batch, save_vocabulary)


class FlaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model.keras"
        self.app = create_app({"TESTING": True, "DATABASE": self.root / "test.db",
                               "MODEL_PATH": self.model, "METRICS_DIR": self.root})
        self.client = self.app.test_client()

    def upload(self, content, filename="reviews.csv"):
        return self.client.post("/api/batch", data={"file": (io.BytesIO(content), filename)})

    def test_pages_and_offline_assets(self):
        for path in ("/", "/dashboard", "/classifier", "/batch", "/history", "/performance",
                     "/static/css/style.css", "/static/js/app.js", "/static/js/csv.js",
                     "/static/js/chart.umd.min.js", "/static/assets/icon.svg"):
            with self.subTest(path=path), self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
        self.assertIn(b"Awaiting training", self.client.get("/").data)

    def test_no_model(self):
        response = self.client.post("/api/predict", json={"text": "I enjoyed it."})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.upload(b"text\nA review").status_code, 503)
        self.assertFalse(self.client.get("/api/metrics").json["available"])
        stats = self.client.get("/api/stats").json
        self.assertEqual(stats["total"], 0)
        self.assertIsNone(stats["average"])

    def test_invalid_reviews(self):
        for value in (" ", None, 5, [], "a" * 5001, "a\x00b"):
            with self.subTest(value=str(value)[:10]):
                self.assertEqual(self.client.post("/api/predict", json={"text": value}).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", json=[]).status_code, 400)

    def test_invalid_csvs_leave_no_history(self):
        for raw in (b"", b"other\nabc", b"text\n", b"text,TEXT\na,b",
                    b'text\n"unclosed', b"text\n\xff", b"text,x\nabc",
                    b"text\n" + b"abc\n" * 201, b"text\n" + b"a" * 5001,
                    b"text,x\ngood,1\n ,2"):
            with self.subTest(prefix=raw[:12]):
                self.assertEqual(self.upload(raw).status_code, 400)
        self.assertEqual(self.upload(b"text\nx", "data.txt").status_code, 400)
        self.assertEqual(self.upload(b"x" * (1024 * 1024 + 1)).status_code, 413)
        self.assertEqual(self.client.get("/api/history").json["total"], 0)

    def test_batch_history_stats_and_deletion(self):
        # Fixed scores exercise API and database contracts only.
        with patch.object(Predictor, "scores", return_value=([0.9, 0.2], 8.0)) as scores:
            response = self.upload(b'\xef\xbb\xbftext,id\r\n"Nice, engaging",1\r\n"Boring\nplot",2')
        self.assertEqual(response.status_code, 200)
        scores.assert_called_once_with(["Nice, engaging", "Boring\nplot"])
        self.assertEqual([row["label"] for row in response.json["results"]], ["Positive", "Negative"])
        stats = self.client.get("/api/stats").json
        self.assertEqual((stats["total"], stats["positive"], stats["negative"]), (2, 1, 1))
        self.assertAlmostEqual(stats["average"], 0.85)
        self.assertEqual(sum(day["count"] for day in stats["days"]), 2)
        data = self.client.get("/api/history?q=NICE&sentiment=Positive").json
        self.assertEqual(data["total"], 1)
        route = "/api/history/" + str(data["rows"][0]["id"])
        self.assertEqual(self.client.delete(route).status_code, 200)
        self.assertEqual(self.client.delete(route).status_code, 404)
        self.assertEqual(self.client.get("/api/stats").json["total"], 1)

    def test_single_labels_and_pagination(self):
        with patch.object(Predictor, "scores", return_value=([0.21], 3.5)):
            result = self.client.post("/api/predict", json={"text": "Slow plot."}).json
        self.assertAlmostEqual(result["confidence"], 0.79)
        self.assertEqual(result["label"], "Negative")
        self.assertEqual(result["inference_ms"], 3.5)
        with patch.object(Predictor, "scores", return_value=([0.5] * 20, 50)):
            self.upload(b"text\n" + b"Review\n" * 20)
        data = self.client.get("/api/history?page=2").json
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["total"], 21)
        self.assertEqual(self.client.get("/api/history?sentiment=Neutral").status_code, 400)
        self.assertEqual(self.client.get("/api/history?page=-1").status_code, 400)

    def test_invalid_output_is_not_stored(self):
        with patch.object(Predictor, "scores", return_value=([float("nan")], 1)):
            self.assertEqual(self.client.post("/api/predict", json={"text": "Review"}).status_code, 503)
        self.assertEqual(self.client.get("/api/stats").json["total"], 0)

    def test_metrics_require_matching_artifacts(self):
        self.model.write_bytes(b"test fixture")
        self.assertFalse(self.client.get("/api/metrics").json["available"])
        checksum = hashlib.sha256(self.model.read_bytes()).hexdigest()
        evaluation = {"model_sha256": checksum, "test_accuracy": 0.75}
        history = {"model_sha256": checksum, "epochs": {"loss": [0.53]}}
        (self.root / "evaluation.json").write_text(json.dumps(evaluation))
        (self.root / "history.json").write_text(json.dumps(history))
        self.assertEqual(self.client.get("/api/metrics").json["evaluation"], evaluation)
        self.model.write_bytes(b"another run")
        self.assertFalse(self.client.get("/api/metrics").json["available"])


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class TensorFlowTests(unittest.TestCase):
    def test_unicode_vocabulary_and_keras_round_trip(self):
        import tensorflow as tf

        reviews = ["lovely\u0085caf\u00e9 story", "dull ending"]
        batch = normalized_batch(reviews)
        vectorizer = make_vectorizer()
        vectorizer.adapt(batch)
        canonical = normalized_batch(["lovely\u2028cafe\u0301\u00a0story", reviews[1]])
        tf.debugging.assert_equal(batch, canonical)
        model = tf.keras.Sequential([tf.keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int64"),
                                     tf.keras.layers.Embedding(vectorizer.vocabulary_size(), 4, mask_zero=True),
                                     tf.keras.layers.LSTM(2), tf.keras.layers.Dense(1, activation="sigmoid")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.keras"
            model.save(path)
            vocab_path = path.with_name(VOCAB_FILE)
            save_vocabulary(vocab_path, vectorizer, digest(path))
            restored = load_vectorizer(vocab_path, digest(path))
            self.assertEqual(restored.get_vocabulary(), vectorizer.get_vocabulary())
            tf.debugging.assert_equal(restored(batch), vectorizer(batch))
            self.assertEqual(restored(normalized_batch(["unseentoken"])).numpy()[0, :2].tolist(), [1, 0])
            with self.assertRaisesRegex(ValueError, "different training runs"):
                load_vectorizer(vocab_path, "wrong hash")
            predictor = Predictor(path)
            first = predictor.scores(reviews)[0]
            tf.debugging.assert_near(first, model(vectorizer(batch), training=False)[:, 0])
            loaded = predictor.model
            self.assertEqual(first, predictor.scores(reviews)[0])
            self.assertIs(loaded, predictor.model)
            self.assertTrue(0 <= first[0] <= 1)


if __name__ == "__main__":
    unittest.main()
