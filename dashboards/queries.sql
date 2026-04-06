-- Throughput (events/sec)
SELECT
  TIMESTAMP_TRUNC(ingest_ts, MINUTE) AS ts_min,
  COUNT(*) / 60.0 AS events_per_sec
FROM `adaptive_pipeline.realtime_events`
WHERE ingest_ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 2 HOUR)
GROUP BY 1
ORDER BY 1;

-- P95 latency by lane
SELECT
  lane,
  APPROX_QUANTILES(TIMESTAMP_DIFF(ingest_ts, publish_ts, MILLISECOND), 100)[OFFSET(95)] AS p95_latency_ms
FROM `adaptive_pipeline.realtime_events`
WHERE ingest_ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 2 HOUR)
GROUP BY lane;

-- Error proxy (missing critical value)
SELECT
  TIMESTAMP_TRUNC(ingest_ts, MINUTE) AS ts_min,
  SAFE_DIVIDE(SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END), COUNT(*)) AS missing_value_ratio
FROM `adaptive_pipeline.realtime_events`
GROUP BY 1
ORDER BY 1;

-- Cost proxy by lane (for dashboarding)
SELECT
  lane,
  COUNT(*) AS events,
  ROUND(COUNT(*) * 0.000001, 6) AS est_streaming_cost_usd
FROM `adaptive_pipeline.realtime_events`
WHERE ingest_ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 DAY)
GROUP BY lane;
