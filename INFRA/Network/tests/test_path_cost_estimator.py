from INFRA.Network import path_cost_estimator


def test_connect_uses_bounded_connection_and_statement_timeouts(
    monkeypatch,
):
    captured = {}

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setenv("CARBON_TOPOLOGY_PASSWORD", "test-password")
    monkeypatch.setattr(
        path_cost_estimator.psycopg,
        "connect",
        fake_connect,
    )

    path_cost_estimator.connect()

    assert captured["connect_timeout"] == 5
    assert captured["options"] == (
        "-c statement_timeout=5000"
    )
    assert captured["dbname"] == "carbon_topology"
    assert captured["user"] == "carbon_research"
