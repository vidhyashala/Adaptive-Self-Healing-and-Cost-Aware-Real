import json
import logging
import time
from datetime import datetime, timezone
from typing import Dict, Iterable, Tuple

import apache_beam as beam
from apache_beam.io.gcp.bigquery import WriteToBigQuery
from apache_beam.options.pipeline_options import PipelineOptions, StandardOptions

from src.common.config import RuntimeConfig, clamp
from src.common.routing import AdaptiveRoutingEngine, RoutingContext, RewardWeights


class ParseJson(beam.DoFn):
    def process(self, element: bytes):
        try:
            data = json.loads(element.decode("utf-8"))
            data["ingest_ts"] = datetime.now(timezone.utc).isoformat()
            yield data
        except Exception as exc:
            logging.exception("parse_failure: %s", exc)


class AnomalyScoreFn(beam.DoFn):
    """Replace with Cloud Run/Vertex AI call in production."""

    def process(self, event: Dict):
        value = float(event.get("value", 0) or 0)
        anomaly = min(1.0, value / 1000.0)
        event["anomaly_score"] = anomaly
        yield event


class AdaptiveRouteFn(beam.DoFn):
    def setup(self):
        self.cfg = RuntimeConfig()
        self.router = AdaptiveRoutingEngine(lanes=["high_performance", "low_cost", "fallback"]) 
        self.weights = RewardWeights(alpha=1.2, beta=1.0, gamma=1.6)

    def process(self, event: Dict, backlog=beam.DoFn.SideInputParam):
        priority = int(event.get("priority", 5) or 5)
        ctx = RoutingContext(
            priority=priority,
            backlog=int(backlog or 0),
            anomaly_score=float(event.get("anomaly_score", 0.0)),
            est_cost_pressure=min(1.0, (int(backlog or 0) / max(self.cfg.backlog_high, 1))),
        )
        lane = self.router.decide_lane(ctx, override=self.cfg.lane_override)

        est_cost = {"high_performance": 1.0, "low_cost": 0.3, "fallback": 0.6}[lane]
        est_latency = {"high_performance": 0.5, "low_cost": 2.0, "fallback": 1.1}[lane]
        reward = self.router.compute_reward(est_cost, est_latency, 0.0, self.weights)
        self.router.update_reward(lane, reward)

        event["lane"] = lane
        event["route_reason"] = {
            "priority": priority,
            "anomaly": event.get("anomaly_score", 0),
            "backlog": int(backlog or 0),
            "reward": reward,
        }
        yield lane, event


class SmartBuffering(beam.DoFn):
    def setup(self):
        self.cfg = RuntimeConfig()

    def process(self, element: Tuple[str, Iterable[Dict]]):
        lane, records = element
        records = list(records)
        target = clamp(
            self.cfg.base_buffer_size + int(len(records) * 0.1),
            self.cfg.base_buffer_size,
            self.cfg.max_buffer_size,
        )
        for idx in range(0, len(records), target):
            batch = records[idx : idx + target]
            for r in batch:
                r["buffer_batch_size"] = len(batch)
                yield r


def run(argv=None):
    options = PipelineOptions(argv)
    options.view_as(StandardOptions).streaming = True
    p = beam.Pipeline(options=options)

    known_args, _ = options.parse_known_args(argv)
    sub = getattr(known_args, "input_subscription", None)
    if not sub:
        raise ValueError("--input_subscription is required")

    backlog_pc = p | "BacklogStatic" >> beam.Create([0])
    backlog_side = beam.pvalue.AsSingleton(backlog_pc)

    events = (
        p
        | "ReadPubSub" >> beam.io.ReadFromPubSub(subscription=sub)
        | "Parse" >> beam.ParDo(ParseJson())
        | "AnomalyScore" >> beam.ParDo(AnomalyScoreFn())
    )

    routed = events | "AdaptiveRoute" >> beam.ParDo(AdaptiveRouteFn(), backlog=backlog_side)

    high_perf = (
        routed
        | "FilterHighPerf" >> beam.Filter(lambda kv: kv[0] == "high_performance")
        | "HighPerfValues" >> beam.Map(lambda kv: kv[1])
    )

    low_cost = (
        routed
        | "FilterLowCost" >> beam.Filter(lambda kv: kv[0] == "low_cost")
        | "LowCostValues" >> beam.Map(lambda kv: kv[1])
        | "LowCostWindow" >> beam.WindowInto(beam.window.FixedWindows(30))
        | "LowCostKey" >> beam.Map(lambda e: (e.get("event_type", "unknown"), e))
        | "LowCostGroup" >> beam.GroupByKey()
        | "LowCostBuffer" >> beam.ParDo(SmartBuffering())
    )

    fallback = (
        routed
        | "FilterFallback" >> beam.Filter(lambda kv: kv[0] == "fallback")
        | "FallbackValues" >> beam.Map(lambda kv: kv[1])
    )

    schema = (
        "event_id:STRING,device_id:STRING,priority:INTEGER,event_type:STRING,"
        "value:FLOAT,publish_ts:TIMESTAMP,ingest_ts:TIMESTAMP,anomaly_score:FLOAT,"
        "lane:STRING,buffer_batch_size:INTEGER"
    )

    project_id = options.get_all_options().get("project")

    high_perf | "WriteHighPerfBQ" >> WriteToBigQuery(
        table="realtime_events",
        dataset="adaptive_pipeline",
        project=project_id,
        schema=schema,
        write_disposition=beam.io.BigQueryDisposition.WRITE_APPEND,
        create_disposition=beam.io.BigQueryDisposition.CREATE_IF_NEEDED,
    )

    low_cost | "WriteLowCostBQ" >> WriteToBigQuery(
        table="buffered_events",
        dataset="adaptive_pipeline",
        project=project_id,
        schema=schema,
        write_disposition=beam.io.BigQueryDisposition.WRITE_APPEND,
        create_disposition=beam.io.BigQueryDisposition.CREATE_IF_NEEDED,
    )

    fallback | "WriteFallbackBQ" >> WriteToBigQuery(
        table="fallback_events",
        dataset="adaptive_pipeline",
        project=project_id,
        schema=schema,
        write_disposition=beam.io.BigQueryDisposition.WRITE_APPEND,
        create_disposition=beam.io.BigQueryDisposition.CREATE_IF_NEEDED,
    )

    result = p.run()
    if options.view_as(StandardOptions).runner == "DirectRunner":
        result.wait_until_finish(duration=60)
        time.sleep(1)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.INFO)
    run()
