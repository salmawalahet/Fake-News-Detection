"""Flask web application for fake news detection."""
import logging
from flask import Flask, render_template, request, jsonify

from src.inference import FakeNewsDetector
from src.utils import setup_logging

# Setup logging
setup_logging(logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Initialize the model (load once at startup)
logger.info("Initializing fake news detector...")
try:
    detector = FakeNewsDetector()
    logger.info("Model loaded successfully!")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    detector = None


@app.route('/')
def home():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for predictions.
    
    Expects JSON: {"text": "news article text"}
    Returns JSON: prediction results
    """
    try:
        # Check if model is loaded
        if detector is None:
            return jsonify({
                'error': 'Model not loaded. Please restart the server.'
            }), 500
        
        # Get text from request
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'No text provided. Please include "text" in your request.'
            }), 400
        
        text = data['text']
        
        # Validate text
        if not text or not text.strip():
            return jsonify({
                'error': 'Text cannot be empty.'
            }), 400
        
        if len(text) < 10:
            return jsonify({
                'error': 'Text too short. Please provide at least 10 characters.'
            }), 400
        
        # Get prediction
        logger.info(f"Processing prediction request (text length: {len(text)} chars)")
        result = detector.predict(text)
        
        return jsonify({
            'success': True,
            'prediction': result['label'],
            'confidence': round(result['confidence'], 2),
            'probabilities': {
                'real': round(result['probabilities']['real'], 2),
                'fake': round(result['probabilities']['fake'], 2)
            }
        })
    
    except ValueError as e:
        # Handle validation errors
        logger.warning(f"Validation error: {e}")
        return jsonify({
            'error': str(e)
        }), 400
    
    except Exception as e:
        # Handle unexpected errors
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({
            'error': 'An unexpected error occurred. Please try again.'
        }), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector is not None
    })


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("Starting Fake News Detection Web App")
    logger.info("=" * 60)
    logger.info("Access the app at: http://localhost:5000")
    logger.info("Press CTRL+C to quit")
    logger.info("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
