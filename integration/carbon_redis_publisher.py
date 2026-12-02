"""Atomic Redis publisher for timestamped GREEN/BROWN carbon snapshots."""

import json
import math
import os
from datetime import datetime, timezone

import redis


REDIS_KEYS = {
    "now_green": "ci:now:green",
    "now_brown": "ci:now:brown",
    "fc_green": "ci:fc:green",
    "fc_brown": "ci:fc:brown",
    "last_green": "ci:last:green",
    "last_brown": "ci:last:brown",
    "cluster_map": "cluster:map",
    "observation_timestamp": "ci:meta:observation_timestamp",
    "published_at": "ci:meta:published_at",
    "forecast_source": "ci:meta:forecast_source",
    "allow_persistence_forecast": "ci:meta:allow_persistence_forecast",
}


def _utc_timestamp(value, field_name):
    if isinstance(value, str):
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    if not isinstance(value, datetime):
        raise TypeError(
            f"{field_name} must be a timezone-aware datetime or ISO string"
        )

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            f"{field_name} must include a timezone"
        )

    return value.astimezone(timezone.utc).isoformat()


def _validate_number(value, field_name):
    number = float(value)

    if not math.isfinite(number) or number < 0:
        raise ValueError(
            f"{field_name} must be finite and non-negative"
        )

    return number


def _validate_forecast(values, field_name):
    if not isinstance(values, (list, tuple)) or len(values) != 24:
        raise ValueError(
            f"{field_name} must contain exactly 24 forecast values"
        )

    return [
        _validate_number(value, f"{field_name}[{index}]")
        for index, value in enumerate(values)
    ]


class CarbonRedisPublisher:
    def __init__(self, client):
        self.client = client

    @classmethod
    def from_env(cls):
        redis_url = os.environ.get("REDIS_URL", "").strip()

        if not redis_url:
            raise ValueError("REDIS_URL is not configured")

        client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )

        return cls(client)

    def publish_snapshot(
        self,
        current_green,
        current_brown,
        forecast_green,
        forecast_brown,
        observation_timestamp,
        published_at,
        forecast_source,
        allow_persistence_forecast=False,
        cluster_map=None,
    ):
        current_green = _validate_number(
            current_green, "current_green"
        )
        current_brown = _validate_number(
            current_brown, "current_brown"
        )

        forecast_green = _validate_forecast(
            forecast_green, "forecast_green"
        )
        forecast_brown = _validate_forecast(
            forecast_brown, "forecast_brown"
        )

        observation_timestamp = _utc_timestamp(
            observation_timestamp,
            "observation_timestamp",
        )
        published_at = _utc_timestamp(
            published_at,
            "published_at",
        )

        observation_dt = datetime.fromisoformat(
            observation_timestamp
        )
        published_dt = datetime.fromisoformat(published_at)

        if published_dt < observation_dt:
            raise ValueError(
                "published_at cannot precede observation_timestamp"
            )

        forecast_source = str(forecast_source).strip().upper()

        if forecast_source not in ("PATCHTST", "PERSISTENCE"):
            raise ValueError(
                "forecast_source must be PATCHTST or PERSISTENCE"
            )

        if not isinstance(allow_persistence_forecast, bool):
            raise TypeError(
                "allow_persistence_forecast must be a boolean"
            )

        if (
            forecast_source == "PERSISTENCE"
            and not allow_persistence_forecast
        ):
            raise ValueError(
                "PERSISTENCE forecast requires explicit permission"
            )

        payload = {
            REDIS_KEYS["now_green"]: str(current_green),
            REDIS_KEYS["now_brown"]: str(current_brown),
            REDIS_KEYS["fc_green"]: json.dumps(forecast_green),
            REDIS_KEYS["fc_brown"]: json.dumps(forecast_brown),
            REDIS_KEYS["last_green"]: str(current_green),
            REDIS_KEYS["last_brown"]: str(current_brown),
            REDIS_KEYS["observation_timestamp"]: observation_timestamp,
            REDIS_KEYS["published_at"]: published_at,
            REDIS_KEYS["forecast_source"]: forecast_source,
            REDIS_KEYS["allow_persistence_forecast"]: (
                "true" if allow_persistence_forecast else "false"
            ),
        }

        if cluster_map is not None:
            payload[REDIS_KEYS["cluster_map"]] = json.dumps(
                cluster_map
            )

        # Redis MSET updates the complete snapshot atomically.
        self.client.mset(payload)
