import os
from datetime import datetime, timezone
from flask import Flask, jsonify, request

app = Flask(__name__)


@app.post('/optimize')
def optimize():
    payload = request.get_json(force=True, silent=True) or {}
    bq_cost_hour = float(payload.get('bq_cost_hour', 0))
    dataflow_cost_hour = float(payload.get('dataflow_cost_hour', 0))
    throughput = max(float(payload.get('throughput_eps', 1)), 1)

    cost_per_million = ((bq_cost_hour + dataflow_cost_hour) / throughput) * 1_000_000 / 3600
    threshold = float(os.getenv('COST_THRESHOLD_PER_MILLION', '2.5'))

    lane_override = 'batch' if cost_per_million > threshold else ''
    buffer_multiplier = 2 if cost_per_million > threshold else 1

    return jsonify({
        'ts': datetime.now(timezone.utc).isoformat(),
        'cost_per_million_events': round(cost_per_million, 4),
        'lane_override': lane_override,
        'buffer_multiplier': buffer_multiplier,
    })


@app.get('/healthz')
def healthz():
    return {'status': 'healthy'}, 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '8080')))
