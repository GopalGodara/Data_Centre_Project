import pandas as pd

from Data import electricity_maps_collector as collector


def sample_row(timestamp, estimated, value):
    return {
        "timestamp": timestamp,
        "zone": "IN-NE",
        "carbon_intensity": value,
        "updated_at": "2026-12-01T08:00:00Z",
        "source": "Electricity Maps",
        "is_estimated": estimated,
        "estimation_method": (
            "ESTIMATED_TIME_SLICER_AVERAGE"
            if estimated is True else None
        ),
        "is_resampled": False,
        "fetched_at": "2026-12-01T09:00:00Z",
    }


def test_fetch_zone_measured_only_rejects_estimates():
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [
                    {
                        "datetime": "2026-12-01T06:00:00Z",
                        "value": 100.0,
                        "isEstimated": False,
                    },
                    {
                        "datetime": "2026-12-01T07:00:00Z",
                        "value": 200.0,
                        "isEstimated": True,
                    },
                    {
                        "datetime": "2026-12-01T08:00:00Z",
                        "value": 300.0,
                        "isEstimated": None,
                    },
                ]
            }

    class FakeSession:
        params = None

        def get(self, url, params, timeout):
            self.params = params
            return FakeResponse()

    session = FakeSession()

    rows = collector.fetch_zone(
        session,
        "IN-NE",
        pd.Timestamp("2026-12-01T00:00:00Z").to_pydatetime(),
        pd.Timestamp("2026-12-01T08:00:00Z").to_pydatetime(),
        disable_estimations=True,
    )

    assert session.params["disableEstimations"] == "true"
    assert len(rows) == 1
    assert rows[0]["is_estimated"] is False
    assert rows[0]["carbon_intensity"] == 100.0


def test_monitoring_stream_retains_measured_and_estimated(
    tmp_path,
):
    output = tmp_path / "monitoring.csv"

    rows = [
        sample_row("2026-12-01T06:00:00Z", False, 100.0),
        sample_row("2026-12-01T07:00:00Z", True, 200.0),
    ]

    count = collector.merge_and_write(
        output,
        rows,
        measured_only=False,
    )

    saved = pd.read_csv(output)

    assert count == 2
    assert len(saved) == 2
    assert set(saved["is_estimated"].astype(str).str.lower()) == {
        "true",
        "false",
    }


def test_measured_stream_rejects_estimated_and_unknown_rows(
    tmp_path,
):
    output = tmp_path / "measured.csv"

    rows = [
        sample_row("2026-12-01T06:00:00Z", False, 100.0),
        sample_row("2026-12-01T07:00:00Z", True, 200.0),
        sample_row("2026-12-01T08:00:00Z", None, 300.0),
    ]

    count = collector.merge_and_write(
        output,
        rows,
        measured_only=True,
    )

    saved = pd.read_csv(output)

    assert count == 1
    assert len(saved) == 1
    assert saved.iloc[0]["carbon_intensity"] == 100.0
    assert str(saved.iloc[0]["is_estimated"]).lower() == "false"


def test_empty_measured_response_preserves_existing_file(
    monkeypatch, tmp_path
):
    monitoring_file = tmp_path / "monitoring.csv"
    measured_file = tmp_path / "measured.csv"

    existing_measured = pd.DataFrame([
        sample_row("2026-11-30T06:00:00Z", False, 123.0)
    ])
    existing_measured.to_csv(measured_file, index=False)
    original_bytes = measured_file.read_bytes()

    monkeypatch.setattr(
        collector, "OUTPUT_FILE", monitoring_file
    )
    monkeypatch.setattr(
        collector, "MEASURED_OUTPUT_FILE", measured_file
    )
    monkeypatch.setenv("EMAPS_TOKEN", "test-token")

    def fake_fetch_zone(
        session,
        zone,
        start,
        end,
        disable_estimations=False,
    ):
        if disable_estimations:
            return []

        return [
            sample_row(
                "2026-12-01T06:00:00Z",
                False,
                100.0,
            ),
            sample_row(
                "2026-12-01T07:00:00Z",
                True,
                200.0,
            ),
        ]

    monkeypatch.setattr(
        collector, "fetch_zone", fake_fetch_zone
    )

    collector.collect(hours=2)

    assert monitoring_file.exists()
    assert measured_file.read_bytes() == original_bytes
