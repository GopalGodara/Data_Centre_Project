from unittest.mock import patch

import pytest

from Serving.scheduler_main import (
    CarbonScheduler,
    HEALTH_THRESHOLD,
    SAFETY_UTIL_LIMIT,
)


def make_window(cpu=0.3, ram=0.4):
    return {
        "cpu": [cpu] * 12,
        "ram": [ram] * 12,
    }


def make_scheduler(health_score=0.8):
    scheduler = CarbonScheduler.__new__(CarbonScheduler)
    scheduler.check_health = lambda node_name, window: health_score
    return scheduler


def test_final_safety_fetches_fresh_telemetry():
    scheduler = make_scheduler()
    fresh_window = make_window(cpu=0.25, ram=0.35)

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        return_value=fresh_window,
    ) as fetch:
        assert scheduler.validate_placement("node-a") is True

    fetch.assert_called_once_with("node-a")


def test_final_safety_rejects_low_tcn_health():
    scheduler = make_scheduler(health_score=HEALTH_THRESHOLD - 0.01)

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        return_value=make_window(),
    ):
        assert scheduler.validate_placement("node-a") is False


@pytest.mark.parametrize(
    "cpu,ram",
    [
        (SAFETY_UTIL_LIMIT, 0.2),
        (0.2, SAFETY_UTIL_LIMIT),
        (0.95, 0.3),
        (0.3, 0.95),
    ],
)
def test_final_safety_rejects_high_cpu_or_ram(cpu, ram):
    scheduler = make_scheduler()

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        return_value=make_window(cpu=cpu, ram=ram),
    ):
        assert scheduler.validate_placement("node-a") is False


def test_final_safety_rejects_unavailable_telemetry():
    from INFRA.Monitoring.get_metrics import MetricsUnavailable

    scheduler = make_scheduler()

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        side_effect=MetricsUnavailable("Prometheus unavailable"),
    ):
        assert scheduler.validate_placement("node-a") is False


def test_final_safety_rejects_tcn_inference_error():
    scheduler = CarbonScheduler.__new__(CarbonScheduler)

    def fail_health(node_name, window):
        raise RuntimeError("TCN inference failed")

    scheduler.check_health = fail_health

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        return_value=make_window(),
    ):
        assert scheduler.validate_placement("node-a") is False


def test_final_safety_accepts_healthy_node():
    scheduler = make_scheduler(health_score=0.8)

    with patch(
        "Serving.scheduler_main.fetch_node_window",
        return_value=make_window(cpu=0.3, ram=0.4),
    ):
        assert scheduler.validate_placement("node-a") is True
