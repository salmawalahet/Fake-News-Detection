# Fake News Detection

A modular machine learning project for detecting fake news articles using both traditional ML (Logistic Regression) and modern deep learning (DistilBERT) approaches.

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for data loading, preprocessing, and model training
- **Multiple Models**: Support for both Logistic Regression (fast, efficient) and Transformer models (high accuracy)
- **Flexible CLI**: Command-line arguments for easy experimentation
- **Progress Tracking**: Visual progress bars and detailed logging
- **Memory Efficient**: Options to limit dataset size for testing and development

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Dataset downloading and loading
│   ├── preprocessor.py     # Text cleaning and preprocessing
│   ├── model.py            # Model definitions (LR & Transformer)
│   └── utils.py            # Logging and utility functions
├── main.py                 # Main training script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLTK data (automatically handled on first run)

## Usage

### Quick Test (Limited Data)
```bash
# Train both models on limited data
python main.py --limit 100 --bert-limit 500
```

### Train Logistic Regression Only
```bash
python main.py --model logistic
```

### Train BERT Only
```bash
python main.py --model bert --epochs 3 --batch-size 32
```

### Full Training (All Data, Both Models)
```bash
python main.py --model both
```

## Command-Line Arguments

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

## Performance

### Logistic Regression
- **Speed**: Very fast training and inference
- **Memory**: Low memory footprint
- **Accuracy**: ~92-94% on test set

### DistilBERT
- **Speed**: Slower but still efficient (smaller than BERT)
- **Memory**: Higher memory usage
- **Accuracy**: ~95-97% on test set

## Dataset

This project uses the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle, which contains:
- **True.csv**: Real news articles
- **Fake.csv**: Fake news articles

The dataset is automatically downloaded using `kagglehub` on first run.

## Improvements Over Original Code

1. **Modularity**: Separated monolithic script into logical modules
2. **CLI Arguments**: No more hardcoded values - everything is configurable
3. **Better Logging**: Professional logging instead of print statements
4. **Progress Bars**: Visual feedback during preprocessing
5. **Type Safety**: Better structured classes with clear interfaces
6. **Documentation**: Comprehensive docstrings and README
7. **Memory Efficiency**: Options to limit data for testing
8. **Reproducibility**: Seed setting for consistent results
