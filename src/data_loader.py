"""Data loading and downloading module."""
import os
import logging
import pandas as pd
import kagglehub

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles downloading and loading the fake news dataset."""
    
    def __init__(self, dataset_name="clmentbisaillon/fake-and-real-news-dataset"):
        """
        Initialize the data loader.
        
        Args:
            dataset_name: Kaggle dataset identifier
        """
        self.dataset_name = dataset_name
        self.dataset_path = None
    
    def download_dataset(self):
        """Download the dataset using kagglehub."""
        logger.info(f"Downloading dataset: {self.dataset_name}")
        self.dataset_path = kagglehub.dataset_download(self.dataset_name)
        logger.info(f"Dataset downloaded to: {self.dataset_path}")
        return self.dataset_path
    
    def load_data(self, limit=None):
        """
        Load and combine the True.csv and Fake.csv files.
        
        Args:
            limit: Optional limit on number of samples to load per class
            
        Returns:
            pd.DataFrame: Combined dataframe with columns ['title', 'text', 'label']
        """
        if self.dataset_path is None:
            self.download_dataset()
        
        logger.info("Loading CSV files...")
        
        # Load with optional limit
        nrows = limit if limit else None
        true_df = pd.read_csv(
            os.path.join(self.dataset_path, 'True.csv'),
            usecols=['title', 'text'],
            nrows=nrows
        )
        fake_df = pd.read_csv(
            os.path.join(self.dataset_path, 'Fake.csv'),
            usecols=['title', 'text'],
            nrows=nrows
        )
        
        # Add labels: 0 = REAL, 1 = FAKE
        true_df['label'] = 0
        fake_df['label'] = 1
        
        # Combine
        df = pd.concat([true_df, fake_df], ignore_index=True)
        
        # Clean up missing values
        df['text'] = df['text'].fillna("").astype(str)
        df['title'] = df['title'].fillna("").astype(str)
        
        logger.info(f"Loaded {len(df)} samples ({len(true_df)} real, {len(fake_df)} fake)")
        
        return df
