terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.35"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "services" {
  for_each = toset([
    "pubsub.googleapis.com",
    "bigquery.googleapis.com",
    "dataflow.googleapis.com",
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
    "cloudbuild.googleapis.com",
    "monitoring.googleapis.com",
  ])
  project = var.project_id
  service = each.value
}

resource "google_storage_bucket" "pipeline_bucket" {
  name                        = "${var.project_id}-adaptive-pipeline"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = true
}

resource "google_pubsub_topic" "ingest_raw" { name = "ingest-raw" }
resource "google_pubsub_topic" "lane_fast" { name = "lane-fast" }
resource "google_pubsub_topic" "lane_batch" { name = "lane-batch" }
resource "google_pubsub_topic" "dlq" { name = "pipeline-dlq" }

resource "google_pubsub_subscription" "ingest_sub" {
  name  = "ingest-sub"
  topic = google_pubsub_topic.ingest_raw.name

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.dlq.id
    max_delivery_attempts = 10
  }
}

resource "google_bigquery_dataset" "adaptive" {
  dataset_id = "adaptive_pipeline"
  location   = var.region
}

resource "google_bigquery_table" "realtime_events" {
  dataset_id = google_bigquery_dataset.adaptive.dataset_id
  table_id   = "realtime_events"
  time_partitioning { type = "DAY"; field = "ingest_ts" }
  clustering = ["event_type", "device_id"]
  schema     = file("${path.module}/schemas/realtime_events.json")
}

resource "google_bigquery_table" "buffered_events" {
  dataset_id = google_bigquery_dataset.adaptive.dataset_id
  table_id   = "buffered_events"
  time_partitioning { type = "DAY"; field = "ingest_ts" }
  clustering = ["event_type", "device_id"]
  schema     = file("${path.module}/schemas/realtime_events.json")
}


resource "google_bigquery_table" "fallback_events" {
  dataset_id = google_bigquery_dataset.adaptive.dataset_id
  table_id   = "fallback_events"
  time_partitioning { type = "DAY"; field = "ingest_ts" }
  clustering = ["event_type", "device_id"]
  schema     = file("${path.module}/schemas/realtime_events.json")
}
