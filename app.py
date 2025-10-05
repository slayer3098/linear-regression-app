# app.py
from flask import Flask, request, jsonify, send_from_directory
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd
import io
import os

app = Flask(__name__, static_folder='.')

def prepare_from_lists(X_list, y_list):
    X = np.array(X_list, dtype=float).reshape(-1, 1)
    y = np.array(y_list, dtype=float)
    return X, y

def train_and_report(X, y):
    # Basic check
    if len(X) < 2 or len(y) < 2:
        return {"error": "Need at least 2 samples."}, 400

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)

    result = {
        "X_train": X_train.flatten().tolist(),
        "y_train": y_train.tolist(),
        "X_test": X_test.flatten().tolist(),
        "y_test": y_test.tolist(),
        "y_pred": [float(x) for x in y_pred.tolist()],
        "r2_score": round(float(score), 3),
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_)
    }
    return result, 200

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

# JSON route for manual input
@app.route('/train', methods=['POST'])
def train_route():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Expected JSON body"}), 400

    # Either accept arrays X and y, or comma strings
    X_in = data.get('X')
    y_in = data.get('y')

    # If provided as strings, split
    if isinstance(X_in, str):
        X_list = [x for x in X_in.split(',') if x.strip() != '']
    else:
        X_list = X_in

    if isinstance(y_in, str):
        y_list = [y for y in y_in.split(',') if y.strip() != '']
    else:
        y_list = y_in

    if not X_list or not y_list or len(X_list) != len(y_list):
        return jsonify({"error": "X and y must be arrays (same length)"}), 400

    try:
        X, y = prepare_from_lists(X_list, y_list)
    except Exception as e:
        return jsonify({"error": f"Invalid numeric values: {e}"}), 400

    result, code = train_and_report(X, y)
    return jsonify(result), code

# File upload route (CSV)
@app.route('/upload', methods=['POST'])
def upload_csv():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    try:
        # read into pandas
        # support both with header and without header
        content = file.read()
        df = None
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception:
            # try without header
            df = pd.read_csv(io.BytesIO(content), header=None)
        if df is None or df.shape[0] == 0:
            return jsonify({"error": "Empty or unreadable CSV"}), 400

        # Prefer header names 'X' and 'y' (case-insensitive)
        cols = [c for c in df.columns]
        lower = [str(c).lower() for c in cols]
        if 'x' in lower and 'y' in lower:
            xcol = cols[lower.index('x')]
            ycol = cols[lower.index('y')]
            X_list = df[xcol].tolist()
            y_list = df[ycol].tolist()
        else:
            # fallback to first two columns
            if df.shape[1] < 2:
                return jsonify({"error": "CSV must contain at least two columns"}), 400
            X_list = df.iloc[:, 0].tolist()
            y_list = df.iloc[:, 1].tolist()

        # drop NaNs
        paired = [(a, b) for a, b in zip(X_list, y_list) if pd.notna(a) and pd.notna(b)]
        if not paired:
            return jsonify({"error": "No valid numeric rows found"}), 400

        X_list = [p[0] for p in paired]
        y_list = [p[1] for p in paired]

        X, y = prepare_from_lists(X_list, y_list)
        result, code = train_and_report(X, y)
        return jsonify(result), code
    except Exception as e:
        return jsonify({"error": f"Failed to process CSV: {e}"}), 500

if __name__ == '__main__':
    # Run on host 0.0.0.0 and port 7860 for Hugging Face Spaces
    app.run(host='0.0.0.0', port=7860)
