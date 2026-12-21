"""Model training and evaluation module."""
import logging
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

logger = logging.getLogger(__name__)


class LogisticRegressionModel:
    """Wrapper for Logistic Regression with HashingVectorizer."""
    
    def __init__(self, n_features=2**17, max_iter=100):
        """
        Initialize the logistic regression model.
        
        Args:
            n_features: Number of features for HashingVectorizer
            max_iter: Maximum iterations for LogisticRegression
        """
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None
        )
        self.classifier = LogisticRegression(max_iter=max_iter)
    
    def train(self, X_train, y_train):
        """Train the model."""
        logger.info("Vectorizing training data...")
        X_train_vec = self.vectorizer.transform(X_train)
        
        logger.info("Training Logistic Regression...")
        self.classifier.fit(X_train_vec, y_train)
        logger.info("Training complete.")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model and return metrics."""
        logger.info("Evaluating model...")
        X_test_vec = self.vectorizer.transform(X_test)
        predictions = self.classifier.predict(X_test_vec)
        
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, digits=4)
        
        logger.info(f"\n{report}")
        logger.info(f"Accuracy: {accuracy:.4f}")
        
        return {
            'accuracy': accuracy,
            'report': report,
            'predictions': predictions
        }


class TransformerModel:
    """Wrapper for transformer-based models (DistilBERT)."""
    
    def __init__(
        self,
        model_name="distilbert-base-uncased",
        output_dir="./models/bert_ckpt",
        max_length=128
    ):
        """
        Initialize the transformer model.
        
        Args:
            model_name: HuggingFace model identifier
            output_dir: Directory to save model checkpoints
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.max_length = max_length
        
        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        logger.info(f"Loading model: {model_name}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2
        )
        
        self.trainer = None
    
    def _create_dataset(self, texts, labels):
        """Create HuggingFace Dataset from texts and labels."""
        df = pd.DataFrame({"text": list(texts), "label": list(labels)})
        return Dataset.from_pandas(df)
    
    def _tokenize_function(self, batch):
        """Tokenize a batch of texts."""
        return self.tokenizer(
            batch["text"],
            truncation=True,
            max_length=self.max_length
        )
    
    def train(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        batch_size=16,
        epochs=1,
        learning_rate=2e-5,
        limit_samples=None
    ):
        """
        Train the transformer model.
        
        Args:
            X_train: Training texts
            y_train: Training labels
            X_val: Validation texts
            y_val: Validation labels
            batch_size: Training batch size
            epochs: Number of training epochs
            learning_rate: Learning rate
            limit_samples: Optional limit on number of samples for quick testing
        """
        logger.info("Preparing datasets...")
        
        ds_train = self._create_dataset(X_train, y_train)
        ds_val = self._create_dataset(X_val, y_val)
        
        if limit_samples:
            logger.info(f"Limiting to {limit_samples} training samples for quick testing")
            ds_train = ds_train.select(range(min(limit_samples, len(ds_train))))
            ds_val = ds_val.select(range(min(limit_samples // 5, len(ds_val))))
        
        logger.info("Tokenizing datasets...")
        ds_train = ds_train.map(self._tokenize_function, batched=True)
        ds_val = ds_val.map(self._tokenize_function, batched=True)
        
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=0.01,
            logging_steps=50,
            load_best_model_at_end=True
        )
        
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=ds_train,
            eval_dataset=ds_val,
            tokenizer=self.tokenizer,
        )
        
        logger.info("Training transformer model...")
        self.trainer.train()
        logger.info("Training complete.")
    
    def evaluate(self, X_test, y_test, limit_samples=None):
        """Evaluate the model."""
        logger.info("Evaluating transformer model...")
        
        ds_test = self._create_dataset(X_test, y_test)
        
        if limit_samples:
            ds_test = ds_test.select(range(min(limit_samples, len(ds_test))))
        
        ds_test = ds_test.map(self._tokenize_function, batched=True)
        
        if self.trainer is None:
            raise ValueError("Model must be trained before evaluation")
        
        metrics = self.trainer.evaluate(ds_test)
        logger.info(f"Evaluation metrics: {metrics}")
        
        return metrics
