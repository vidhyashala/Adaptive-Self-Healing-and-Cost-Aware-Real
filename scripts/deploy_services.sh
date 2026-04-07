#!/usr/bin/env bash
set -euo pipefail
PROJECT_ID=${1:?project id required}
REGION=${2:-us-central1}

for svc in self_healing schema_evolution cost_optimizer anomaly_gateway; do
  gcloud run deploy "${svc}-svc" \
    --source "src/services/${svc}" \
    --region "$REGION" \
    --project "$PROJECT_ID" \
    --allow-unauthenticated

done

echo "Services deployed"
