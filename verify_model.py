"""Reload the saved IMDb classifier and exercise the Flask prediction route."""
import math
import tempfile
from pathlib import Path

from tensorflow import keras

from app import ROOT, create_app
from preprocessing import VOCAB_FILE, digest, load_vectorizer, normalized_batch

EXAMPLES = [
    ("Positive", "The story was moving and the performances were wonderful."),
    ("Negative", "The dull dialogue and predictable plot made this film a disappointment."),
]


def main():
    path = ROOT / "models" / "sentiment_model.keras"
    vectorizer = load_vectorizer(path.with_name(VOCAB_FILE), digest(path))
    model = keras.models.load_model(path, compile=False)
    texts = [review for _, review in EXAMPLES]
    ids = vectorizer(normalized_batch(texts))
    scores = model(ids, training=False).numpy().ravel().tolist()
    print(f"Loaded {vectorizer.vocabulary_size():,} token IDs. Model input: {model.input_shape}.")

    with tempfile.TemporaryDirectory() as tmp:
        client = create_app({"TESTING": True, "DATABASE": Path(tmp) / "history.db"}).test_client()
        mismatches = []
        for (expected, text), score in zip(EXAMPLES, scores, strict=True):
            response = client.post("/api/predict", json={"text": text})
            result = response.get_json()
            if response.status_code != 200:
                raise RuntimeError(f"POST /api/predict returned {response.status_code}: {result}")
            label = "Positive" if score >= 0.5 else "Negative"
            if (not 0 <= score <= 1 or result["label"] != label or
                    not math.isclose(result["probabilities"]["positive"], score, abs_tol=1e-5)):
                raise RuntimeError(f"Endpoint and saved model disagree for {text!r}: {result}, {score}")
            print(f"HTTP {response.status_code} | {label} | P(positive)={score:.6f} | {text}")
            if label != expected:
                mismatches.append(f"expected {expected}, got {label} for {text!r}")
        if client.get("/api/history").get_json()["total"] != len(texts):
            raise RuntimeError("Endpoint predictions were not recorded in the temporary database.")
        if mismatches:
            raise SystemExit("Example classification mismatch: " + "; ".join(mismatches))


if __name__ == "__main__":
    main()
