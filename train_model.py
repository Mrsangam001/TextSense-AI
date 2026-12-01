"""Train and evaluate the raw-text IMDb sentiment classifier on a CPU."""
import argparse
import json
import re
import tarfile
import tempfile
from pathlib import Path
from contextlib import ExitStack

from preprocessing import (SEQUENCE_LENGTH, VOCAB_FILE, digest, load_vectorizer,
                           make_vectorizer, normalized_batch, save_vocabulary)

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "aclImdb_v1.tar.gz"
SEED = 42
BATCH_SIZE = 32
REVIEW = re.compile(r"aclImdb/(train|test)/(neg|pos)/(\d+)_(\d+)\.txt")


def get_archive():
    """Use the local, checksum-verified IMDb archive."""
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Place the IMDb archive at {ARCHIVE}.")
    verify_archive(ARCHIVE)
    return ARCHIVE


def verify_archive(path):
    if digest(path, "md5") != "7c2ac02c03563afcf9b574c7e56c153a":
        raise ValueError("Unexpected dataset checksum. Check data/aclImdb_v1.tar.gz against the official archive.")


def read_reviews(path):
    """Read only labeled review files. No files from the archive are extracted."""
    import pandas as pd

    records = []
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            match = REVIEW.fullmatch(member.name)
            if not match or not member.isfile():
                continue
            split, polarity, index, stars = match.groups()
            positive = polarity == "pos"
            if int(stars) not in (range(7, 11) if positive else range(1, 5)):
                raise ValueError(f"Unexpected rating for {member.name}")
            with archive.extractfile(member) as review:
                text = review.read().decode("utf-8").strip()
            if not text:
                raise ValueError(f"Empty review in {member.name}")
            records.append((split, int(positive), int(index), text))
    frame = pd.DataFrame(records, columns=["split", "label", "review_id", "text"])
    counts = frame.groupby(["split", "label"]).size()
    if len(counts) != 4 or not (counts == 12500).all() or frame.duplicated(["split", "label", "review_id"]).any():
        raise ValueError("Expected 12,500 distinct labeled reviews in each official split/class.")
    return frame


def split_reviews(frame, quick):
    from sklearn.model_selection import train_test_split

    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    if quick:
        train = train.groupby("label").sample(n=1250, random_state=SEED)
        test = test.groupby("label").sample(n=250, random_state=SEED)
    train, validation = train_test_split(train, test_size=0.2, stratify=train.label, random_state=SEED)
    return train, validation, test


def train_model(quick):
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    tf.keras.utils.set_random_seed(SEED)
    train, validation, test = split_reviews(read_reviews(get_archive()), quick)

    training_text = normalized_batch(train.text)
    vectorizer = make_vectorizer()
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(training_text).batch(BATCH_SIZE))

    def dataset(frame, shuffle=False):
        text = training_text if shuffle else normalized_batch(frame.text)
        data = tf.data.Dataset.from_tensor_slices((text, frame.label.to_numpy(dtype=np.float32)))
        if shuffle:
            data = data.shuffle(len(frame), seed=SEED)
        return data.batch(BATCH_SIZE).map(lambda x, y: (vectorizer(x), y)).prefetch(1)

    train_ds = dataset(train, shuffle=True)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int64"),
        tf.keras.layers.Embedding(vectorizer.vocabulary_size(), 64, mask_zero=True),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=dataset(validation), epochs=5, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    ], verbose=2).history

    # The official test split is used only after all training choices are complete.
    probabilities = model.predict(dataset(test).map(lambda text, label: text), verbose=0).ravel()
    predicted = (probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(test.label, predicted, average="binary", zero_division=0)
    metrics = {
        "mode": "quick" if quick else "full",
        "train_size": len(train), "validation_size": len(validation), "test_size": len(test),
        "test_accuracy": float(accuracy_score(test.label, predicted)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "confusion_matrix": confusion_matrix(test.label, predicted, labels=[0, 1]).tolist(),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
    }
    for folder in ["models", "metrics"]:
        (ROOT / folder).mkdir(exist_ok=True)
    # Stage the complete run before replacing the current model and reports.
    with ExitStack() as cleanup:
        def staged_file(destination):
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix,
                                             delete=False) as temp:
                path = Path(temp.name)
            cleanup.callback(path.unlink, missing_ok=True)
            return path

        model_path = ROOT / "models" / "sentiment_model.keras"
        vocab_path = model_path.with_name(VOCAB_FILE)
        model_file = staged_file(model_path)
        model.save(model_file)
        model_hash = digest(model_file)
        vocab_file = staged_file(vocab_path)
        save_vocabulary(vocab_file, vectorizer, model_hash)
        restored = load_vectorizer(vocab_file, model_hash)
        tf.debugging.assert_equal(restored(training_text[:32]), vectorizer(training_text[:32]))
        metrics["model_sha256"] = model_hash
        reports = {"evaluation.json": metrics, "history.json": {"model_sha256": model_hash, "epochs": history}}
        replacements = []
        for filename, report in reports.items():
            destination = ROOT / "metrics" / filename
            staged = staged_file(destination)
            staged.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            replacements.append((staged, destination))
        for staged, destination in [*replacements, (vocab_file, vocab_path), (model_file, model_path)]:
            staged.replace(destination)
    print(f"Saved {metrics['mode']} model. Held-out test accuracy: {metrics['test_accuracy']:.2%}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use 2,000 training, 500 validation and 500 test reviews.")
    args = parser.parse_args()
    try:
        train_model(args.quick)
    except (OSError, ValueError, ImportError, tarfile.TarError) as error:
        parser.exit(1, f"Training stopped: {error}\nSee README.md for setup and offline dataset instructions.\n")
