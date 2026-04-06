#!/usr/bin/env bash
set -euo pipefail
PROJECT_ID=${1:?project id required}
REGION=${2:-us-central1}

gcloud config set project "$PROJECT_ID"
gcloud services enable pubsub.googleapis.com bigquery.googleapis.com dataflow.googleapis.com run.googleapis.com aiplatform.googleapis.com cloudbuild.googleapis.com
python -m pip install -r requirements.txt

echo "Bootstrap complete for $PROJECT_ID in $REGION"
