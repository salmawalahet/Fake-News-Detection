// ===========================
// DOM ELEMENTS
// ===========================
const form = document.getElementById('prediction-form');
const textarea = document.getElementById('news-text');
const charCounter = document.getElementById('char-counter');
const analyzeBtn = document.getElementById('analyze-btn');
const btnText = analyzeBtn.querySelector('.btn-text');
const btnLoader = analyzeBtn.querySelector('.btn-loader');

const inputCard = document.querySelector('.input-card');
const resultsCard = document.getElementById('results-card');
const errorCard = document.getElementById('error-card');

const predictionBadge = document.getElementById('prediction-badge');
const badgeIcon = document.getElementById('badge-icon');
const badgeText = document.getElementById('badge-text');

const confidenceValue = document.getElementById('confidence-value');
const confidenceFill = document.getElementById('confidence-fill');

const probReal = document.getElementById('prob-real');
const probFake = document.getElementById('prob-fake');
const probRealFill = document.getElementById('prob-real-fill');
const probFakeFill = document.getElementById('prob-fake-fill');

const errorMessage = document.getElementById('error-message');
const retryBtn = document.getElementById('retry-btn');
const analyzeAnotherBtn = document.getElementById('analyze-another');

// ===========================
// CHARACTER COUNTER
// ===========================
textarea.addEventListener('input', () => {
    const length = textarea.value.length;
    charCounter.textContent = length;

    // Change color based on length
    if (length < 10) {
        charCounter.style.color = 'var(--color-accent-danger)';
    } else {
        charCounter.style.color = 'var(--color-accent-primary)';
    }
});

// ===========================
// FORM SUBMISSION
// ===========================
form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const text = textarea.value.trim();

    // Client-side validation
    if (!text) {
        showError('Please enter some text to analyze.');
        return;
    }

    if (text.length < 10) {
        showError('Text too short. Please provide at least 10 characters.');
        return;
    }

    // Show loading state
    setLoading(true);
    hideCards();

    try {
        // Make prediction request
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });

        const data = await response.json();

        if (!response.ok) {
            // Handle error response
            throw new Error(data.error || 'Failed to analyze text');
        }

        // Show results
        displayResults(data);

    } catch (error) {
        console.error('Error:', error);
        showError(error.message || 'An unexpected error occurred. Please try again.');
    } finally {
        setLoading(false);
    }
});

// ===========================
// DISPLAY RESULTS
// ===========================
function displayResults(data) {
    // Hide other cards
    inputCard.style.display = 'none';
    errorCard.style.display = 'none';

    // Update prediction badge
    const isFake = data.prediction === 'FAKE';
    predictionBadge.className = 'prediction-badge ' + (isFake ? 'fake' : 'real');
    badgeIcon.textContent = isFake ? '✕' : '✓';
    badgeText.textContent = data.prediction + ' NEWS';

    // Update confidence
    confidenceValue.textContent = data.confidence + '%';
    confidenceFill.style.width = '0%'; // Reset for animation
    setTimeout(() => {
        confidenceFill.style.width = data.confidence + '%';
    }, 100);

    // Update probabilities
    probReal.textContent = data.probabilities.real.toFixed(1) + '%';
    probFake.textContent = data.probabilities.fake.toFixed(1) + '%';

    probRealFill.style.width = '0%'; // Reset for animation
    probFakeFill.style.width = '0%';
    setTimeout(() => {
        probRealFill.style.width = data.probabilities.real + '%';
        probFakeFill.style.width = data.probabilities.fake + '%';
    }, 100);

    // Show results card with animation
    resultsCard.style.display = 'block';
    resultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ===========================
// ERROR HANDLING
// ===========================
function showError(message) {
    inputCard.style.display = 'none';
    resultsCard.style.display = 'none';

    errorMessage.textContent = message;
    errorCard.style.display = 'block';
    errorCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function hideCards() {
    resultsCard.style.display = 'none';
    errorCard.style.display = 'none';
}

// ===========================
// LOADING STATE
// ===========================
function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;

    if (isLoading) {
        btnText.style.display = 'none';
        btnLoader.style.display = 'flex';
        btnLoader.style.alignItems = 'center';
        btnLoader.style.justifyContent = 'center';
    } else {
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
    }
}

// ===========================
// RETRY & RESET HANDLERS
// ===========================
retryBtn.addEventListener('click', () => {
    errorCard.style.display = 'none';
    inputCard.style.display = 'block';
    inputCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
});

analyzeAnotherBtn.addEventListener('click', () => {
    resultsCard.style.display = 'none';
    inputCard.style.display = 'block';
    textarea.value = '';
    charCounter.textContent = '0';
    inputCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
});

// ===========================
// INITIALIZATION
// ===========================
console.log('Fake News Detector initialized! 🔍');
