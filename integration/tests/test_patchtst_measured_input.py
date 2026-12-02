import pandas as pd
import pytest

from ml_models.patchtst import serve_patchtst


ZONES = ["IN-NE", "IN-NO", "IN-SO"]


def make_measured_data():
    """Create 168 complete, recent measured hourly observations."""
    end = pd.Timestamp.now(tz="UTC").floor("h")
    timestamps = pd.date_range(
        end=end,
        periods=168,
        freq="h",
    )

    rows = []

    for zone_index, zone in enumerate(ZONES):
        for timestamp in timestamps:
            rows.append({
                "timestamp": timestamp,
                "zone": zone,
                "carbon_intensity": 100.0 + zone_index * 100.0,
                "is_estimated": False,
            })

    return pd.DataFrame(rows), timestamps


def configure_csv(monkeypatch, tmp_path, df):
    path = tmp_path / "carbon_test.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(serve_patchtst, "CSV_PATH", path)
    return path


def test_estimated_observations_are_excluded(
    monkeypatch, tmp_path
):
    df, timestamps = make_measured_data()

    # Add newer estimated observations. These must not become
    # the latest timestamp or enter the measured model window.
    estimated_timestamp = timestamps[-1] + pd.Timedelta(hours=1)

    estimated_rows = [
        {
            "timestamp": estimated_timestamp,
            "zone": zone,
            "carbon_intensity": 9999.0,
            "is_estimated": True,
        }
        for zone in ZONES
    ]

    df = pd.concat(
        [df, pd.DataFrame(estimated_rows)],
        ignore_index=True,
    )

    configure_csv(monkeypatch, tmp_path, df)

    values, current, latest, estimated_count = (
        serve_patchtst.load_latest_cluster_window(
            ZONES, max_age_hours=2
        )
    )

    assert len(values) == 168
    assert current == pytest.approx(200.0)
    assert latest == timestamps[-1]
    assert estimated_count == 0
    assert (values == 200.0).all()


def test_missing_provenance_column_is_rejected(
    monkeypatch, tmp_path
):
    df, _ = make_measured_data()
    df = df.drop(columns=["is_estimated"])

    configure_csv(monkeypatch, tmp_path, df)

    with pytest.raises(
        ValueError,
        match="is_estimated",
    ):
        serve_patchtst.load_latest_cluster_window(
            ZONES, max_age_hours=2
        )


def test_incomplete_measured_window_is_rejected(
    monkeypatch, tmp_path
):
    df, _ = make_measured_data()

    # Remove one measured observation from the latest window.
    missing_timestamp = df.iloc[0]["timestamp"]
    missing_zone = df.iloc[0]["zone"]

    df = df[
        ~(
            (df["timestamp"] == missing_timestamp)
            & (df["zone"] == missing_zone)
        )
    ]

    configure_csv(monkeypatch, tmp_path, df)

    with pytest.raises(
        ValueError,
        match="Missing measured hourly observations",
    ):
        serve_patchtst.load_latest_cluster_window(
            ZONES, max_age_hours=2
        )


def test_complete_fresh_measured_window_is_accepted(
    monkeypatch, tmp_path
):
    df, timestamps = make_measured_data()
    configure_csv(monkeypatch, tmp_path, df)

    values, current, latest, estimated_count = (
        serve_patchtst.load_latest_cluster_window(
            ZONES, max_age_hours=2
        )
    )

    assert values.shape == (168,)
    assert values.dtype.name == "float32"
    assert current == pytest.approx(200.0)
    assert latest == timestamps[-1]
    assert estimated_count == 0
    assert pd.notna(latest)
    assert (values == 200.0).all()
