"""Text preprocessing module."""
import re
import string
import logging
import pandas as pd
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Handles text cleaning and preprocessing."""
    
    def __init__(self):
        """Initialize the preprocessor and download required NLTK data."""
        self._download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    @staticmethod
    def _download_nltk_data():
        """Download required NLTK datasets."""
        for resource in ['punkt', 'stopwords', 'wordnet']:
            try:
                nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else f'corpora/{resource}')
            except LookupError:
                logger.info(f"Downloading NLTK resource: {resource}")
                nltk.download(resource, quiet=True)
    
    def clean_text(self, text):
        """
        Clean and preprocess a single text string.
        
        Args:
            text: Raw text string
            
        Returns:
            str: Cleaned and preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
        
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        
        # Tokenize, lemmatize, and remove stopwords
        tokens = word_tokenize(text)
        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token.isalpha() and token not in self.stop_words
        ]
        
        return " ".join(tokens)
    
    def preprocess_dataframe(self, df, text_column='text', show_progress=True):
        """
        Preprocess all texts in a dataframe.
        
        Args:
            df: Input dataframe
            text_column: Name of column containing text to preprocess
            show_progress: Whether to show progress bar
            
        Returns:
            pd.DataFrame: Dataframe with added 'clean' column
        """
        logger.info(f"Preprocessing {len(df)} texts...")
        
        tqdm.pandas(desc="Cleaning texts", disable=not show_progress)
        df['clean'] = df[text_column].progress_apply(self.clean_text)
        
        # Remove empty texts
        original_len = len(df)
        df = df[df['clean'].str.len() > 0].reset_index(drop=True)
        removed = original_len - len(df)
        
        if removed > 0:
            logger.info(f"Removed {removed} empty texts after preprocessing")
        
        logger.info(f"Preprocessing complete. {len(df)} samples remaining.")
        
        return df
