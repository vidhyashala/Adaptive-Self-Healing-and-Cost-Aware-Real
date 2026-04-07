import argparse
import json
import random
import time
from datetime import datetime, timezone
from google.cloud import pubsub_v1


def build_event(i: int, schema_drift_prob: float = 0.05) -> dict:
    event = {
        "event_id": f"evt-{i}",
        "device_id": f"dev-{random.randint(1, 500)}",
        "priority": random.randint(1, 10),
        "event_type": random.choice(["telemetry", "transaction", "log"]),
        "value": round(random.random() * 1000, 3),
        "publish_ts": datetime.now(timezone.utc).isoformat(),
    }
    if random.random() < schema_drift_prob:
        drift = random.choice(["missing", "extra", "type"])
        if drift == "missing":
            event.pop("value", None)
        elif drift == "extra":
            event["new_field_v2"] = random.choice(["a", "b", "c"])
        else:
            event["value"] = str(event["value"])
    return event


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--topic", default="ingest-raw")
    p.add_argument("--qps", type=int, default=200)
    p.add_argument("--duration_sec", type=int, default=120)
    p.add_argument("--schema_drift_prob", type=float, default=0.05)
    args = p.parse_args()

    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(args.project, args.topic)

    interval = 1.0 / max(args.qps, 1)
    total = args.qps * args.duration_sec
    for i in range(total):
        payload = build_event(i, args.schema_drift_prob)
        publisher.publish(topic_path, json.dumps(payload).encode("utf-8"))
        time.sleep(interval)

    print(f"Published {total} events to {topic_path}")


if __name__ == "__main__":
    main()
