"""Model inference module for fake news detection."""
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


class FakeNewsDetector:
    """Inference wrapper for the trained fake news detection model."""
    
    def __init__(self, model_path="./models/bert_ckpt/checkpoint-63", max_length=128):
        """
        Initialize the detector with a trained model.
        
        Args:
            model_path: Path to the trained model checkpoint
            max_length: Maximum sequence length for tokenization
        """
        self.max_length = max_length
        self.preprocessor = TextPreprocessor()
        
        logger.info(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        
        # Set to evaluation mode
        self.model.eval()
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        logger.info(f"Model loaded successfully on {self.device}")
    
    def predict(self, text):
        """
        Predict whether the given text is fake or real news.
        
        Args:
            text: Raw news article text
            
        Returns:
            dict: {
                'prediction': int (0=Real, 1=Fake),
                'label': str ('REAL' or 'FAKE'),
                'confidence': float (0-100),
                'probabilities': list of probabilities for each class
            }
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Preprocess the text
        logger.debug("Preprocessing text...")
        cleaned_text = self.preprocessor.clean_text(text)
        
        if not cleaned_text or not cleaned_text.strip():
            raise ValueError("Text contains no valid content after preprocessing")
        
        # Tokenize
        logger.debug("Tokenizing...")
        inputs = self.tokenizer(
            cleaned_text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get prediction
        logger.debug("Running inference...")
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(probabilities, dim=-1).item()
        
        # Convert to percentages
        probs = probabilities[0].cpu().numpy().tolist()
        confidence = max(probs) * 100
        
        result = {
            'prediction': prediction,
            'label': 'FAKE' if prediction == 1 else 'REAL',
            'confidence': confidence,
            'probabilities': {
                'real': probs[0] * 100,
                'fake': probs[1] * 100
            }
        }
        
        logger.info(f"Prediction: {result['label']} (confidence: {confidence:.2f}%)")
        
        return result
    
    def predict_batch(self, texts):
        """
        Predict for multiple texts at once.
        
        Args:
            texts: List of raw news article texts
            
        Returns:
            list: List of prediction dictionaries
        """
        return [self.predict(text) for text in texts]
