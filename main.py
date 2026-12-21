"""Main training script for fake news detection."""
import argparse
import logging

from sklearn.model_selection import train_test_split

from src.data_loader import DataLoader
from src.model import LogisticRegressionModel, TransformerModel
from src.preprocessor import TextPreprocessor
from src.utils import set_seed, setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train fake news detection models"
    )
    
    # Data arguments
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of samples per class (for testing)'
    )
    
    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        choices=['logistic', 'bert', 'both'],
        default='both',
        help='Which model to train'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=1,
        help='Number of training epochs for transformer'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size for transformer training'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=2e-5,
        help='Learning rate for transformer'
    )
    parser.add_argument(
        '--bert-limit',
        type=int,
        default=1000,
        help='Limit samples for BERT training (for memory efficiency)'
    )
    
    # Other arguments
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_args()
    
    # Setup
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(log_level)
    set_seed(args.seed)
    
    logger.info("=" * 60)
    logger.info("Fake News Detection Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Configuration: {vars(args)}")
    
    # Step 1: Load data
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: Loading Data")
    logger.info("=" * 60)
    
    data_loader = DataLoader()
    df = data_loader.load_data(limit=args.limit)
    
    # Step 2: Preprocess text
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Preprocessing Text")
    logger.info("=" * 60)
    
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df)
    
    # Step 3: Split data
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Splitting Data")
    logger.info("=" * 60)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        df['clean'].values,
        df['label'].values,
        test_size=0.2,
        random_state=args.seed,
        stratify=df['label'].values
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=args.seed,
        stratify=y_temp
    )
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    logger.info(f"Test samples: {len(X_test)}")
    
    # Step 4: Train Logistic Regression
    if args.model in ['logistic', 'both']:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: Training Logistic Regression")
        logger.info("=" * 60)
        
        lr_model = LogisticRegressionModel()
        lr_model.train(X_train, y_train)
        lr_results = lr_model.evaluate(X_test, y_test)
        
        logger.info(f"\nLogistic Regression Final Accuracy: {lr_results['accuracy']:.4f}")
    
    # Step 5: Train Transformer
    if args.model in ['bert', 'both']:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Training Transformer Model")
        logger.info("=" * 60)
        
        transformer = TransformerModel()
        transformer.train(
            X_train,
            y_train,
            X_val,
            y_val,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            limit_samples=args.bert_limit
        )
        
        bert_results = transformer.evaluate(
            X_test,
            y_test,
            limit_samples=args.bert_limit // 5
        )
        
        logger.info(f"\nTransformer Model Results: {bert_results}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
