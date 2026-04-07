output "bucket" {
  value = google_storage_bucket.pipeline_bucket.name
}

output "dataset" {
  value = google_bigquery_dataset.adaptive.dataset_id
}
