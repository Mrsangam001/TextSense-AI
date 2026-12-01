# TextSense AI

**Classify the sentiment of English movie reviews with a TensorFlow LSTM.** TextSense AI is a local Flask application that predicts positive or negative sentiment for a single review or a CSV file. It stores predictions in SQLite and displays the model's training curves and held-out IMDb test results.

This college project covers the full machine learning workflow, from preparing labeled text and training a model to serving predictions in a browser. After setup and training, it runs offline. Python serves the entire app, including the HTML, CSS, JavaScript, and Chart.js assets.

[Quick start](#quick-start-on-windows) · [Using the app](#using-the-app) · [Model and dataset](#model-and-dataset) · [Evaluation](#evaluation) · [API](#api) · [Troubleshooting](#troubleshooting)

## Quick start on Windows

You need Windows x64, **64-bit Python 3.12**, PowerShell, and a browser. Training uses the CPU. You'll need internet access to install packages and obtain the IMDb archive unless you already have local copies.

### 1. Get the source and install dependencies

On GitHub, select **Code → Download ZIP**, extract it, and open PowerShell inside the extracted folder. If Git is already installed, you can instead copy the HTTPS URL from GitHub's **Code** menu and run the following.

```powershell
$repoUrl = Read-Host 'Paste the GitHub repository HTTPS URL'
git clone $repoUrl TextSense-AI
Set-Location .\TextSense-AI
```

Run setup once from the folder containing `app.py`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

The script creates or reuses `.venv312`, installs [the Python dependencies](requirements.txt), checks the imports, and creates the working folders. The execution policy applies only to the launched PowerShell process. If Python 3.12 is already installed but setup cannot locate it, pass the actual path to its executable.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -PythonExe 'C:\Path\To\Python312\python.exe'
```

If you already have a working `.venv312` in this checkout, continue to the dataset step.

### 2. Get the IMDb dataset and train the model

Download the original [Stanford IMDb archive](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz) and place it at `data\aclImdb_v1.tar.gz`. Leave the archive compressed. The training script reads it locally and checks its MD5 checksum. Git ignores the dataset and the generated model files, so a fresh clone needs training before it can classify reviews.

```powershell
.\.venv312\Scripts\python.exe train_model.py --quick
.\.venv312\Scripts\python.exe -X utf8 verify_model.py
```

Quick mode uses 2,000 training, 500 validation, and 500 test reviews. For a larger run, omit `--quick`. That uses 20,000 training, 5,000 validation, and 25,000 test reviews, so it takes longer on a CPU.

### 3. Start the website

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

Open the [local TextSense AI website](http://127.0.0.1:5000/), select **Text classifier**, and try the positive and negative examples. The server opens on port 5000 and keeps running while the PowerShell command is active. Press **Ctrl+C** to stop it. After retraining, restart Flask so it loads the new model and vocabulary.

## Using the app

| Page | What you can do |
| --- | --- |
| Home | Read the project overview and open the dashboard. |
| Dashboard | View total predictions, positive and negative counts, average confidence, and seven days of activity. These describe your saved predictions. |
| Text classifier | Enter up to 5,000 characters. See the label, both class probabilities, confidence, and model processing time. |
| Batch analysis | Upload a UTF-8 CSV with a `text` column and download the results alongside the original columns. The file limit is 1 MiB and 200 review rows. |
| Prediction history | Search review text, filter by sentiment, browse results, and delete individual entries. |
| Model performance | Compare training and validation curves and view test accuracy, precision, recall, F1, and the confusion matrix for the current model. |

The following is a complete example CSV. Save it as `reviews.csv` in UTF-8. Extra columns such as `review_id` are optional.

```csv
review_id,text
1,"The story was moving, and the performances were wonderful."
2,"The dull dialogue and predictable plot made this film a disappointment."
```

The web export adds `predicted_label`, `confidence`, `inference_ms`, and `class_probabilities`. The original review text and results are stored locally in `data/predictions.sqlite3`. A batch is saved in one SQLite transaction after all rows pass validation and inference succeeds.

## Model and dataset

The [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) contains 25,000 labeled training reviews and 25,000 labeled test reviews, balanced between positive and negative. The script uses the labeled reviews and skips 50,000 unlabeled examples. IMDb ratings from 1–4 map to negative (`0`), and ratings from 7–10 map to positive (`1`). A stratified split creates validation data from the official training partition. Quick mode also samples a balanced subset of the official test partition. The vocabulary is fitted on the training text, and the official test partition is reserved for final evaluation.

```mermaid
flowchart LR
    A["Stanford IMDb archive"] --> B["Train, validation, and test sets"]
    B --> C["Normalize and fit vocabulary on training text"]
    C --> D["Train and evaluate integer-input LSTM"]
    C --> V["vocabulary.json"]
    D --> M["sentiment_model.keras"]
    D --> E["Training and evaluation JSON"]
    U["Browser or CSV upload"] --> F["Flask and shared preprocessing"]
    V --> F
    M --> F
    F --> S["Prediction response and SQLite history"]
    E --> P["Model performance page"]
```

[preprocessing.py](preprocessing.py) is shared by training and Flask. It applies Unicode NFKC normalization and collapses Unicode whitespace before Keras lowercases the text, strips punctuation, and splits on whitespace. `TextVectorization` converts reviews to sequences of 200 integer IDs, with a vocabulary limit of 10,000 IDs including padding (`0`) and unknown words (`1`). Longer reviews are truncated and shorter reviews are padded. The embedding masks padding. [Keras TextVectorization documentation](https://keras.io/api/layers/preprocessing_layers/text/text_vectorization/)

| Stage | Configuration |
| --- | --- |
| Input | Sequence of 200 token IDs |
| Embedding | 64 dimensions per token with padding masked |
| LSTM | 32 units |
| Dense and dropout | 16 ReLU units followed by dropout of 0.3 |
| Output | One sigmoid unit that estimates the positive score |
| Training | Adam, binary cross-entropy, batch size 32, up to 5 epochs |
| Early stopping | Monitor validation loss, patience of 1, restore the best weights |

The app labels a review **Positive** when the sigmoid score is at least `0.5`. Otherwise it labels it **Negative**. The negative score is `1 - positive score`. Confidence is the higher of the two scores. A high confidence score can still accompany a wrong prediction.

### Why the vocabulary is saved separately

A legacy model embedded its text vectorizer in the Keras archive. One learned token contained Unicode U+0085 (NEXT LINE). When the legacy newline-delimited asset was read using Python's `splitlines()`, that character acted as another line break and produced duplicate empty terms. Keras rejected the vocabulary during model load.

The current model accepts integer sequences. Training saves the exact ordered vocabulary as UTF-8 JSON, and Flask rebuilds the vectorizer from that list. A SHA-256 hash in the vocabulary ties the token IDs to the corresponding model, and the loader verifies the reserved IDs and vocabulary order. Keep these files together when copying a trained model. Embedding rows depend on token positions, so editing, sorting, or deduplicating a vocabulary can change predictions.

| Generated file | Contents |
| --- | --- |
| `models/sentiment_model.keras` | Numerical Keras model and trained weights |
| `models/vocabulary.json` | Ordered tokens and the SHA-256 hash of the matching model |
| `metrics/history.json` | Training and validation accuracy and loss by epoch |
| `metrics/evaluation.json` | Dataset counts, test metrics, confusion matrix, and best epoch |

## Evaluation

The saved **quick-training run** achieved **69.20% test accuracy** on 500 held-out IMDb reviews with the weights restored from epoch 3. These are results for one run. New runs can produce different values.

| Metric | Result | Meaning |
| --- | ---: | --- |
| Test accuracy | 69.20% | Share of all test predictions that were correct |
| Positive precision | 73.08% | Share of predicted positives that were truly positive |
| Positive recall | 60.80% | Share of actual positives that the model found |
| Positive F1 | 66.38% | Harmonic mean of positive precision and recall |

| Actual label | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 194 | 56 |
| Positive | 98 | 152 |

The Model performance page reads the metrics for the current model. If the files are missing or belong to a different run, the page shows an availability message instead of measurements.

## API

The local base URL is `http://127.0.0.1:5000`.

| Method and path | Input and result |
| --- | --- |
| `POST /api/predict` | Send JSON containing a `text` string. Returns the label, confidence, probabilities, and inference time in milliseconds. |
| `POST /api/batch` | Send a multipart upload using the field `file`. Returns a `results` array in CSV row order. |
| `GET /api/history` | Optional parameters `q`, `sentiment` (`Positive` or `Negative`), and `page` (starts at 1). Returns up to 20 records per page. |
| `DELETE /api/history/<id>` | Delete one prediction by its numeric ID. |
| `GET /api/stats` | Read counts, average confidence, and daily prediction totals. |
| `GET /api/metrics` | Read the current model's evaluation and training history, or an availability message. |

With Flask running, send a real prediction request from a second PowerShell window. A successful request adds a row to local history. Confidence and class probabilities in the JSON response use a 0–1 scale.

```powershell
$review = @{ text = 'The story was moving and the performances were wonderful.' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:5000/api/predict' -ContentType 'application/json' -Body $review |
    ConvertTo-Json -Depth 5
```

The API returns HTTP `400` for invalid input, `413` for oversized uploads, and `503` when prediction is unavailable. Check the response's `error` field when present.

## Verification

Run these commands from the repository root. They work independently of the live server.

```powershell
.\.venv312\Scripts\python.exe -X utf8 verify_model.py
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

[verify_model.py](verify_model.py) reloads the saved model and vocabulary in a fresh Python process, classifies two example reviews, and checks that Flask returns the same scores and records both predictions in a temporary SQLite database. It also checks that each example receives its expected label. The [unit tests](tests/test_app.py) exercise input validation, history, statistics, missing artifacts, and the Unicode vocabulary and Keras round trip.

## Repository layout

```text
TextSense-AI/
├── app.py              # Flask routes and TensorFlow inference
├── train_model.py      # IMDb data preparation, model training, and evaluation
├── preprocessing.py    # Unicode normalization and ordered vocabulary
├── verify_model.py     # Saved model and Flask prediction checks
├── database.py         # SQLite history and dashboard queries
├── setup.ps1           # Windows environment setup
├── start.ps1           # Starts the local Flask server
├── requirements.txt    # Flask, TensorFlow, Keras, NumPy, Pandas, scikit-learn
├── templates/          # HTML pages rendered by Flask
├── static/             # CSS, vanilla JavaScript, icon, and bundled Chart.js
├── tests/              # Automated checks
├── data/               # Local IMDb archive and SQLite database
├── models/             # Generated Keras model and vocabulary
└── metrics/            # Generated JSON reports
```

The active web app lives in `templates/` and `static/`. The earlier `frontend/` prototype is present in this workspace for reference. See [.gitignore](.gitignore) for the excluded virtual environment, dataset, model outputs, local database, and backup folder. SQLite is included with Python.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Setup cannot find Python 3.12 | Pass the path to a working 64-bit Python 3.12 executable with `-PythonExe`. Inaccessible Windows Store aliases can fail this check. |
| TensorFlow fails to import | Confirm you are running the interpreter under `.venv312` and consult the official Windows CPU requirements, including the Microsoft Visual C++ runtime. [TensorFlow installation guide](https://www.tensorflow.org/install/pip) |
| Pip cannot reach its package index | Use a local wheel directory as described below. |
| The trainer cannot find the dataset or reports a checksum error | Use the original Stanford `aclImdb_v1.tar.gz` archive at `data/aclImdb_v1.tar.gz`. |
| Predictions are unavailable or the vocabulary does not match | Run `verify_model.py`. Use the model and vocabulary from the same run, or retrain with `--quick`, then restart Flask. |
| The browser displays `Unexpected token '<'` | The API returned an HTML error page where the browser expected JSON. Check the startup terminal for the Python error, run `verify_model.py`, and use the local Flask URL on port 5000. |
| Port 5000 is already in use | Stop the previous TextSense AI server in its terminal with **Ctrl+C**, then run the startup script again. |
| A CSV is rejected | Check the UTF-8 encoding, `text` header, consistent column counts, quoting around commas, and review and file limits. |

<details>
<summary>Install Python dependencies from downloaded wheels</summary>

On a connected Windows x64 machine using Python 3.12, run this from a copy of the repository.

```powershell
py -3.12 -m pip download --only-binary=:all: --dest .\wheelhouse -r .\requirements.txt
```

Copy the `wheelhouse` folder to the offline repository. From its root, create `.venv312` if needed and install the wheels.

```powershell
if (-not (Test-Path .\.venv312\Scripts\python.exe)) {
    py -3.12 -m venv .venv312
}
.\.venv312\Scripts\python.exe -m pip install --no-index --find-links .\wheelhouse -r .\requirements.txt
.\.venv312\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
```

</details>

## Limitations and future work

The model makes a binary prediction for English movie-review text. Neutral or mixed opinions can be forced into either class. Sarcasm, unfamiliar words, reviews outside the movie domain, and truncation at 200 tokens can all reduce accuracy. The service and database are designed for local use on one computer.

Future experiments could compare the LSTM with a TF–IDF baseline, measure performance on a second review domain, or calibrate confidence scores before treating them as probabilities.
