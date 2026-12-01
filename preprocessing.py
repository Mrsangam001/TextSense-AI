"""Shared IMDb text normalization, token IDs and vocabulary persistence."""
import hashlib
import json
import unicodedata

MAX_TOKENS = 10000
SEQUENCE_LENGTH = 200
VOCAB_FILE = "vocabulary.json"


def digest(path, algorithm="sha256"):
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def normalized_batch(texts):
    import tensorflow as tf

    # Python recognizes Unicode whitespace such as U+0085, NBSP and U+2028.
    strings = [" ".join(unicodedata.normalize("NFKC", text).split()) for text in texts]
    return tf.constant(strings, dtype=tf.string)


def make_vectorizer(vocabulary=None):
    from tensorflow import keras

    return keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS, output_sequence_length=SEQUENCE_LENGTH,
        standardize="lower_and_strip_punctuation", split="whitespace",
        output_mode="int", vocabulary=vocabulary,
    )


def save_vocabulary(path, vectorizer, model_hash):
    payload = {"model_sha256": model_hash, "tokens": vectorizer.get_vocabulary()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vectorizer(path, model_hash):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["model_sha256"] != model_hash:
        raise ValueError("Vocabulary and model belong to different training runs.")
    tokens = payload["tokens"]
    if (not isinstance(tokens, list) or tokens[:2] != ["", "[UNK]"]
            or len(tokens) > MAX_TOKENS or not all(isinstance(t, str) for t in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError("Invalid vocabulary or reserved token indices.")
    vectorizer = make_vectorizer(tokens)
    if vectorizer.get_vocabulary() != tokens:
        raise ValueError("Restoring the vocabulary changed token indices.")
    return vectorizer
