import os
import joblib
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
MODEL_PATH = os.getenv('MODEL_PATH', '/models/model.joblib')


try:
    model = joblib.load(MODEL_PATH)
except Exception:
    model = None


@app.post('/score')
def score():
    payload = request.get_json(force=True)
    value = float(payload.get('value', 0))
    priority = float(payload.get('priority', 5))

    if model is not None:
        pred = model.decision_function(np.array([[value, priority]])).tolist()[0]
        score = float(1 / (1 + np.exp(-pred)))
    else:
        score = min(1.0, value / 1000.0)

    return jsonify({'anomaly_score': score, 'is_anomaly': score > float(os.getenv('ANOMALY_THRESHOLD', '0.85'))})


@app.get('/healthz')
def healthz():
    return {'status': 'healthy'}, 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '8080')))
