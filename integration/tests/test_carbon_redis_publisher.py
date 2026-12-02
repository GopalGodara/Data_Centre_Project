import json
from datetime import datetime, timedelta, timezone

import pytest

from integration.carbon_redis_publisher import (
    CarbonRedisPublisher,
    REDIS_KEYS,
)


class FakeRedis:
    def __init__(self):
        self.data = {}

    def mset(self, payload):
        self.data.update(payload)
        return True


def valid_snapshot():
    now = datetime.now(timezone.utc)

    return {
        "current_green": 300.0,
        "current_brown": 550.0,
        "forecast_green": [310.0] * 24,
        "forecast_brown": [560.0] * 24,
        "observation_timestamp": now - timedelta(minutes=10),
        "published_at": now,
        "forecast_source": "PATCHTST",
        "allow_persistence_forecast": False,
    }


def test_publisher_writes_complete_timestamped_snapshot():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    publisher.publish_snapshot(**valid_snapshot())

    assert len(client.data) == 10

    assert REDIS_KEYS["observation_timestamp"] in client.data
    assert REDIS_KEYS["published_at"] in client.data
    assert client.data[REDIS_KEYS["forecast_source"]] == "PATCHTST"
    assert client.data[REDIS_KEYS["allow_persistence_forecast"]] == "false"

    assert len(json.loads(client.data[REDIS_KEYS["fc_green"]])) == 24
    assert len(json.loads(client.data[REDIS_KEYS["fc_brown"]])) == 24


def test_publisher_rejects_incomplete_forecast():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    values = valid_snapshot()
    values["forecast_green"] = [300.0]

    with pytest.raises(ValueError):
        publisher.publish_snapshot(**values)

    assert client.data == {}


def test_publisher_rejects_negative_carbon():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    values = valid_snapshot()
    values["current_green"] = -1.0

    with pytest.raises(ValueError):
        publisher.publish_snapshot(**values)

    assert client.data == {}


def test_publisher_rejects_naive_timestamp():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    values = valid_snapshot()
    values["observation_timestamp"] = datetime.now()

    with pytest.raises(ValueError):
        publisher.publish_snapshot(**values)

    assert client.data == {}


def test_publisher_rejects_persistence_without_explicit_permission():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    values = valid_snapshot()
    values["forecast_source"] = "PERSISTENCE"

    with pytest.raises(ValueError, match="explicit permission"):
        publisher.publish_snapshot(**values)

    assert client.data == {}


def test_publisher_accepts_explicitly_permitted_persistence():
    client = FakeRedis()
    publisher = CarbonRedisPublisher(client)

    values = valid_snapshot()
    values["forecast_source"] = "PERSISTENCE"
    values["allow_persistence_forecast"] = True

    publisher.publish_snapshot(**values)

    assert client.data[REDIS_KEYS["forecast_source"]] == "PERSISTENCE"
    assert client.data[REDIS_KEYS["allow_persistence_forecast"]] == "true"
