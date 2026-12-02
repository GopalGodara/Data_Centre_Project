import json
from datetime import datetime, timedelta, timezone

import pytest

from Serving.scheduler_main import CarbonScheduler, REDIS_KEYS


class FakeRedis:
    def __init__(self, values):
        self.values = values

    def mget(self, keys):
        return [self.values.get(key) for key in keys]


def make_snapshot():
    now = datetime.now(timezone.utc)

    return {
        REDIS_KEYS["now_green"]: "300.0",
        REDIS_KEYS["now_brown"]: "550.0",
        REDIS_KEYS["fc_green"]: json.dumps([310.0] * 24),
        REDIS_KEYS["fc_brown"]: json.dumps([560.0] * 24),
        REDIS_KEYS["observation_timestamp"]: (
            now - timedelta(minutes=10)
        ).isoformat(),
        REDIS_KEYS["published_at"]: now.isoformat(),
        REDIS_KEYS["forecast_source"]: "PATCHTST",
        REDIS_KEYS["allow_persistence_forecast"]: "false",
    }


def make_scheduler(snapshot):
    scheduler = CarbonScheduler.__new__(CarbonScheduler)
    scheduler.r = FakeRedis(snapshot)
    return scheduler


def test_fresh_carbon_snapshot_is_accepted():
    scheduler = make_scheduler(make_snapshot())

    result = scheduler.read_carbon_from_redis()

    assert result["c_green"] == 0.3
    assert result["c_brown"] == 0.55
    assert result["fc_green"] == 0.31
    assert result["fc_brown"] == 0.56
    assert result["forecast_source"] == "PATCHTST"
    assert result["allow_persistence_forecast"] is False

    observation = datetime.fromisoformat(
        result["observation_timestamp"]
    )
    published = datetime.fromisoformat(result["published_at"])

    assert observation.tzinfo is not None
    assert published.tzinfo is not None
    assert published == datetime.fromisoformat(
        scheduler.r.values[REDIS_KEYS["published_at"]]
    )
    assert timedelta(minutes=9) < (
        datetime.now(timezone.utc) - observation
    ) < timedelta(minutes=11)



def test_stale_carbon_snapshot_is_rejected():
    snapshot = make_snapshot()
    old_time = (
        datetime.now(timezone.utc) - timedelta(hours=3)
    ).isoformat()

    snapshot[REDIS_KEYS["observation_timestamp"]] = old_time

    scheduler = make_scheduler(snapshot)

    with pytest.raises(ValueError, match="stale"):
        scheduler.read_carbon_from_redis()


def test_missing_carbon_key_is_rejected():
    snapshot = make_snapshot()
    snapshot.pop(REDIS_KEYS["published_at"])

    scheduler = make_scheduler(snapshot)

    with pytest.raises(ValueError, match="incomplete"):
        scheduler.read_carbon_from_redis()


def test_malformed_forecast_json_is_rejected():
    snapshot = make_snapshot()
    snapshot[REDIS_KEYS["fc_green"]] = "not-json"

    scheduler = make_scheduler(snapshot)

    with pytest.raises(ValueError):
        scheduler.read_carbon_from_redis()


def test_forecast_with_invalid_late_value_is_rejected():
    snapshot = make_snapshot()
    forecast = [310.0] * 24
    forecast[17] = float("nan")

    snapshot[REDIS_KEYS["fc_green"]] = json.dumps(forecast)

    scheduler = make_scheduler(snapshot)

    with pytest.raises(ValueError, match="non-finite"):
        scheduler.read_carbon_from_redis()


def test_forecast_with_wrong_length_is_rejected():
    snapshot = make_snapshot()
    snapshot[REDIS_KEYS["fc_brown"]] = json.dumps([560.0] * 23)

    scheduler = make_scheduler(snapshot)

    with pytest.raises(ValueError, match="24 values"):
        scheduler.read_carbon_from_redis()
