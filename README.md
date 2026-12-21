# Fake News Detection

A modular machine learning project and Flask web application for detecting fake news articles using both traditional ML (Logistic Regression) and deep learning (DistilBERT).

## Features

- **Modular Architecture**: Dedicated modules for data loading, text preprocessing, model training, and inference
- **Multiple Models**: Support for both Logistic Regression (fast, lightweight) and DistilBERT (transformer-based)
- **Web Interface & API**: Flask web app (`app.py`) with a UI and JSON `/predict` and `/health` endpoints
- **Flexible CLI**: Command-line arguments in `main.py` for training and experimentation
- **Progress Tracking**: Visual progress bars and structured logging
- **Memory Efficient**: Options to limit dataset size for quick testing and development

## Project Structure

```
.
├── app.py                  # Flask web application
├── main.py                 # Main training script
├── requirements.txt        # Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Dataset downloading and loading
│   ├── inference.py        # Trained model inference wrapper (FakeNewsDetector)
│   ├── model.py            # Model definitions (Logistic Regression & Transformer)
│   ├── preprocessor.py     # Text cleaning and preprocessing
│   └── utils.py            # Logging and utility functions
├── static/
│   ├── script.js           # Frontend logic
│   └── style.css           # Web UI styling
├── templates/
│   └── index.html          # Web UI template
└── README.md
```

## Installation

1. Create and activate a virtual environment (recommended):
```bash
python -m venv .venv
```
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. NLTK data is downloaded automatically on first run.

## Usage

### 1. Train Models (`main.py`)

```bash
# Quick test with limited data
python main.py --limit 100 --bert-limit 500

# Train Logistic Regression only
python main.py --model logistic

# Train DistilBERT only
python main.py --model bert --epochs 3 --batch-size 32

# Train both models on all data
python main.py --model both
```

#### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--limit` | int | None | Limit samples per class for quick testing |
| `--model` | str | both | Model to train: `logistic`, `bert`, or `both` |
| `--epochs` | int | 1 | Number of training epochs for transformer |
| `--batch-size` | int | 16 | Batch size for transformer training |
| `--learning-rate` | float | 2e-5 | Learning rate for transformer |
| `--bert-limit` | int | 1000 | Sample limit for BERT (memory efficiency) |
| `--seed` | int | 42 | Random seed for reproducibility |
| `--verbose` | flag | False | Enable verbose logging |

### 2. Run the Web Application (`app.py`)

Make sure a trained DistilBERT checkpoint exists at `./models/bert_ckpt/checkpoint-63` (or update `model_path` in `src/inference.py`), then start the Flask server:

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

#### API Endpoints

- `GET /` — Serves the web UI.
- `GET /health` — Returns server and model status (`{"status": "healthy", "model_loaded": true|false}`).
- `POST /predict` — Classifies an article.
  - Request JSON: `{"text": "Your news article text (at least 10 characters)..."}`
  - Response JSON:
    ```json
    {
      "success": true,
      "prediction": "REAL",
      "confidence": 98.42,
      "probabilities": {
        "real": 98.42,
        "fake": 1.58
      }
    }
    ```

## Performance

### Logistic Regression
- **Speed**: Very fast training and inference
- **Memory**: Low memory footprint
- **Accuracy**: ~92-94% on test set

### DistilBERT
- **Speed**: Slower than Logistic Regression, efficient for a transformer
- **Memory**: Higher memory usage
- **Accuracy**: ~95-97% on test set

## Dataset

This project uses the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle, which contains:
- **True.csv**: Real news articles
- **Fake.csv**: Fake news articles

The dataset is automatically downloaded using `kagglehub` on first run.
