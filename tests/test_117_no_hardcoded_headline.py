"""scripts/117 must not carry hard-coded headline numbers (they go stale)."""
from pathlib import Path
import re

SRC = (Path(__file__).resolve().parents[1] / "scripts" / "117_final_ratings.py").read_text(encoding="utf-8")


def test_no_stale_headline_numbers():
    for tok in ["70.3", "68.3", "64.9", "65.8", "1645", "518", "0.0006", "0.021",
                "39/59", "14/19", "P=0.959", "R7. ", "1 of 31", "48.1%"]:
        assert tok not in SRC, f"hard-coded headline token {tok!r} in 117"


def test_reads_live_artifacts_and_has_out_arg():
    assert "headline_concentration.json" in SRC
    assert "--out" in SRC
    assert re.search(r"build_teammate_pairs", SRC)


def test_wired_into_run_ratings():
    sh = (Path(__file__).resolve().parents[1] / "scripts" / "run_ratings.sh").read_text(encoding="utf-8")
    assert sh.index("83_rating_predictive_value.py") < sh.index("117_final_ratings.py")
