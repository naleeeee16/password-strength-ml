#!/usr/bin/env python
"""Flask web app for password strength prediction."""

from flask import Flask, render_template_string, request, jsonify
import numpy as np
import os
import scipy.sparse as sp
import joblib
from zxcvbn import zxcvbn

app = Flask(__name__)

# Rule-based classifier
class RuleBasedClassifier:
    def __init__(self, thresholds):
        self.thresholds = thresholds

    def predict(self, X):
        # X is sparse matrix; extract length (first feature)
        if sp.issparse(X):
            X = X.toarray()
        lengths = X[:, 0]
        predictions = []
        for length in lengths:
            if length < self.thresholds[1]:  # < 8: very_weak or weak
                if length < self.thresholds[0]:  # < 6: very_weak
                    predictions.append(0)  # very_weak
                else:
                    predictions.append(1)  # weak
            elif length < self.thresholds[3]:  # < 10: medium
                predictions.append(2)  # medium
            elif length < self.thresholds[4]:  # < 15: strong
                predictions.append(3)  # strong
            else:
                predictions.append(4)  # very_strong
        return np.array(predictions)

# Load models
MODEL_FILES = {
    'Random Forest': 'models/random_forest.pkl',  # 431 MB, not in the repo (see README)
    'XGBoost': 'models/xgboost.pkl',
    'Decision Tree': 'models/decision_tree.pkl',
    'Logistic Regression': 'models/logistic_regression.pkl',
    'LinearSVC': 'models/linear_svc.pkl',
    'Baseline-Majority': 'models/baseline_majority.pkl',
}
# Skip models that have not been trained locally
models = {name: joblib.load(path) for name, path in MODEL_FILES.items() if os.path.exists(path)}
models['Baseline-RuleBased'] = RuleBasedClassifier([6.0, 8.0, 8.0, 10.0, 15.0])
tfidf = joblib.load('models/tfidf_vectorizer.pkl')

LABELS = ['very_weak', 'weak', 'medium', 'strong', 'very_strong']
COLORS = {
    'very_weak': '#8B0000',
    'weak': '#FF6B6B',
    'medium': '#FFA500',
    'strong': '#90EE90',
    'very_strong': '#006400'
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Password Strength Detector</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            padding: 40px;
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .input-section {
            display: flex;
            gap: 10px;
            margin-bottom: 30px;
        }
        input {
            flex: 1;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        input:focus {
            outline: none;
            border-color: #667eea;
        }
        button {
            padding: 15px 30px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: background 0.3s;
        }
        button:hover { background: #764ba2; }

        .results {
            display: none;
        }
        .results.show { display: block; }

        .true-label {
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            color: white;
            font-size: 24px;
            font-weight: bold;
            margin-bottom: 20px;
        }

        .stats {
            background: #f5f5f5;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            font-size: 14px;
        }

        .models-table {
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 20px;
        }
        .models-table th {
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
        }
        .models-table td {
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }
        .models-table tr:hover { background: #f9f9f9; }

        .prediction-label {
            font-weight: bold;
            padding: 5px 10px;
            border-radius: 5px;
            color: white;
        }

        .match { color: green; font-weight: bold; }
        .no-match { color: red; font-weight: bold; }

        .agreement {
            text-align: center;
            padding: 15px;
            background: #f0f0f0;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔐 Password Strength Detection</h1>
        <p class="subtitle">Machine learning models compared with zxcvbn</p>

        <div class="input-section">
            <input type="text" id="password" placeholder="Enter a password..." />
            <button onclick="analyze()">🔍 Analyze</button>
        </div>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing...</p>
        </div>

        <div class="results" id="results"></div>
    </div>

    <script>
        async function analyze() {
            const password = document.getElementById('password').value;
            if (!password) {
                alert('Please enter a password');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').innerHTML = '';
            document.getElementById('results').classList.remove('show');

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ password })
                });

                const data = await response.json();
                document.getElementById('loading').style.display = 'none';

                if (data.error) {
                    document.getElementById('results').innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                    document.getElementById('results').classList.add('show');
                    return;
                }

                const predictions_html = data.predictions.map(p => `
                    <tr>
                        <td>${p.model}</td>
                        <td>
                            <span class="prediction-label" style="background-color: ${p.color};">
                                ${p.prediction.toUpperCase()}
                            </span>
                        </td>
                        <td>${p.match ? '<span class="match">✓</span>' : '<span class="no-match">✗</span>'}</td>
                    </tr>
                `).join('');

                const html = `
                    <div class="true-label" style="background-color: ${data.true_color};">
                        ZXCVBN: ${data.true_label.toUpperCase()}
                    </div>

                    <div class="stats">
                        <strong>zxcvbn Score:</strong> ${data.zxcvbn_score}/4<br/>
                        <strong>Crack Time:</strong> ${data.crack_time}<br/>
                        <strong>Length:</strong> ${data.features.length} |
                        <strong>Uppercase:</strong> ${data.features.uppercase} |
                        <strong>Digits:</strong> ${data.features.digits} |
                        <strong>Special:</strong> ${data.features.special} |
                        <strong>Entropy:</strong> ${data.features.entropy}
                    </div>

                    <h3>Model Predictions</h3>
                    <table class="models-table">
                        <tr>
                            <th>Model</th>
                            <th>Prediction</th>
                            <th>Match</th>
                        </tr>
                        ${predictions_html}
                    </table>

                    <div class="agreement">
                        <strong>Model Consensus:</strong> ${data.correct}/${data.total} models agree with zxcvbn (${data.accuracy.toFixed(0)}%)
                    </div>
                `;

                document.getElementById('results').innerHTML = html;
                document.getElementById('results').classList.add('show');
            } catch (error) {
                document.getElementById('loading').style.display = 'none';
                document.getElementById('results').innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
                document.getElementById('results').classList.add('show');
            }
        }

        // Allow Enter key
        document.getElementById('password').addEventListener('keypress', e => {
            if (e.key === 'Enter') analyze();
        });
    </script>
</body>
</html>
"""

def extract_features(pwd):
    features = {
        'length': len(pwd),
        'uppercase': sum(1 for c in pwd if c.isupper()),
        'lowercase': sum(1 for c in pwd if c.islower()),
        'digits': sum(1 for c in pwd if c.isdigit()),
        'special': sum(1 for c in pwd if c in '!@#$%^&*()-_=+[]{}|;:,.<>?'),
    }

    # Binary features
    features['has_uppercase'] = 1 if features['uppercase'] > 0 else 0
    features['has_digit'] = 1 if features['digits'] > 0 else 0
    features['has_special'] = 1 if features['special'] > 0 else 0

    # Ratios
    features['ratio_digits'] = features['digits'] / features['length'] if features['length'] > 0 else 0
    features['ratio_special'] = features['special'] / features['length'] if features['length'] > 0 else 0

    # Unique chars and diversity
    features['unique_chars'] = len(set(pwd))
    features['char_diversity'] = features['unique_chars'] / features['length'] if features['length'] > 0 else 0

    # Entropy
    if features['length'] > 0:
        counts = np.array([pwd.count(c) for c in set(pwd)])
        probs = counts / features['length']
        features['entropy'] = -np.sum(probs * np.log2(probs))
    else:
        features['entropy'] = 0

    return features

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    password = data.get('password', '')[:72]  # zxcvbn limit

    if not password:
        return jsonify({'error': 'No password provided'})

    try:
        # zxcvbn
        zxcvbn_result = zxcvbn(password)
        zxcvbn_score = zxcvbn_result['score']
        true_label = LABELS[zxcvbn_score]

        # Features
        feat_dict = extract_features(password)
        hc_cols = ['length', 'uppercase', 'lowercase', 'digits', 'special', 'has_uppercase', 'has_digit', 'has_special', 'ratio_digits', 'ratio_special', 'entropy', 'unique_chars', 'char_diversity']
        X_hc = np.array([feat_dict[col] for col in hc_cols]).reshape(1, -1)

        # TF-IDF
        X_tfidf = tfidf.transform([password])
        X_combined = sp.hstack([sp.csr_matrix(X_hc), X_tfidf])

        # Predictions
        predictions = []
        correct = 0
        for model_name, model in models.items():
            pred_idx = model.predict(X_combined)[0]
            pred_label = LABELS[pred_idx]
            match = pred_label == true_label
            if match:
                correct += 1

            predictions.append({
                'model': model_name,
                'prediction': pred_label,
                'color': COLORS[pred_label],
                'match': match
            })

        return jsonify({
            'true_label': true_label,
            'true_color': COLORS[true_label],
            'zxcvbn_score': zxcvbn_score,
            'crack_time': zxcvbn_result['crack_times_display']['offline_slow_hashing_1e4_per_second'],
            'features': {
                'length': feat_dict['length'],
                'uppercase': feat_dict['uppercase'],
                'lowercase': feat_dict['lowercase'],
                'digits': feat_dict['digits'],
                'special': feat_dict['special'],
                'entropy': f"{feat_dict['entropy']:.2f}"
            },
            'predictions': predictions,
            'correct': correct,
            'total': len(predictions),
            'accuracy': (correct / len(predictions)) * 100
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("Starting Flask app on http://localhost:5000")
    print("Open your browser and navigate to http://localhost:5000")
    app.run(debug=False, host='127.0.0.1', port=5000)
