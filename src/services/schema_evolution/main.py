import os
from flask import Flask, request, jsonify
from google.cloud import bigquery

app = Flask(__name__)


@app.post('/schema/sync')
def schema_sync():
    payload = request.get_json(force=True)
    table_id = payload['table_id']
    incoming = payload['fields']

    client = bigquery.Client()
    table = client.get_table(table_id)
    existing = {f.name: f for f in table.schema}
    new_schema = list(table.schema)

    for f in incoming:
        name, typ = f['name'], f['type']
        if name not in existing:
            new_schema.append(bigquery.SchemaField(name, typ, mode='NULLABLE'))

    if len(new_schema) > len(table.schema):
        table.schema = new_schema
        client.update_table(table, ['schema'])

    return jsonify({'table_id': table_id, 'old_fields': len(table.schema), 'new_fields': len(new_schema)})


@app.get('/healthz')
def healthz():
    return {'status': 'healthy'}, 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '8080')))
