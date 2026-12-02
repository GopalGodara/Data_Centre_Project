import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.carbon_routing_env import CarbonRoutingEnv
from environment.cluster_zones import cluster_zones

GREEN = ["IN-NE", "IN-NO", "IN-SO"]
BROWN = ["IN-EA", "IN-WE"]
CSV = ROOT / "data" / "carbon_train_data.csv"


def test_env_state_shape():
    env = CarbonRoutingEnv(csv_path=str(CSV), green_zone=GREEN, brown_zone=BROWN)
    s, _ = env.reset(seed=0)
    assert s.shape == (6,)


def test_env_rejects_non_list_zones():
    with pytest.raises(TypeError):
        CarbonRoutingEnv(csv_path=str(CSV), green_zone="IN-NE", brown_zone=BROWN)


def test_cluster_assignment_matches_contract():
    green, brown, _ = cluster_zones(str(CSV))
    assert green == GREEN
    assert brown == BROWN


def test_cluster_contrast_positive():
    _, _, contrast = cluster_zones(str(CSV))
    assert contrast > 100.0


def test_csv_columns_match_contract():
    df = pd.read_csv(CSV)
    assert list(df.columns) == ["timestamp", "zone", "carbon_intensity", "renewable_pct"]


def test_no_national_zone_row():
    df = pd.read_csv(CSV)
    bad = df["zone"].astype(str).str.strip().str.upper().isin(["IN", "NATIONAL", "MAINLAND"])
    assert not bad.any()