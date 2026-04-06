import os
from datetime import datetime, timezone
from flask import Flask, request, jsonify

app = Flask(__name__)


@app.post('/control-loop')
def control_loop():
    payload = request.get_json(force=True, silent=True) or {}
    backlog = int(payload.get('pubsub_backlog', 0))
    error_rate = float(payload.get('transform_error_rate', 0))
    lag_sec = int(payload.get('watermark_lag_sec', 0))

    actions = []
    if backlog > int(os.getenv('BACKLOG_SPIKE_THRESHOLD', '50000')):
        actions.append('scale_dataflow_workers')
        actions.append('override_route=batch')
    if error_rate > float(os.getenv('ERROR_RATE_THRESHOLD', '0.05')):
        actions.append('restart_failing_step')
    if lag_sec > int(os.getenv('LAG_THRESHOLD_SEC', '120')):
        actions.append('drain_and_relaunch_job')

    if not actions:
        actions.append('no_op')

    return jsonify({
        'ts': datetime.now(timezone.utc).isoformat(),
        'status': 'ok',
        'actions': actions,
    })


@app.get('/healthz')
def healthz():
    return {'status': 'healthy'}, 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '8080')))
