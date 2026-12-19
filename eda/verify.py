"""Check exported EDA artifacts against the labelled source, independently of plotting."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/eda"


def table(name):
    return pd.read_csv(OUT / "tables" / f"{name}.csv")


def verify():
    source = pd.read_csv(ROOT / "data/train_test.csv").set_index("load_id").sort_index()
    ledger = table("trip_rates").set_index("load_id").sort_index()
    assert len(source) == 48000 and ledger.index.is_unique
    pd.testing.assert_frame_equal(ledger[source.columns], source, check_dtype=False)
    valid = source.weight > 0
    np.testing.assert_allclose(ledger.usd_mile, source.posted_rate / source.distance)
    np.testing.assert_allclose(ledger.usd_lb, source.posted_rate / source.weight.where(valid),
                               equal_nan=True)
    assert ledger.usd_lb.count() == valid.sum() == 47408
    keys = ["pickup", "delivery", "equipment"]
    groups = source.assign(valid_lb=source.weight.where(valid)).groupby(keys)
    stats = table("route_equipment").set_index(keys).sort_index()
    pd.testing.assert_index_equal(stats.index, groups.size().index)
    np.testing.assert_array_equal(stats.trips, groups.size())
    np.testing.assert_allclose(stats.mean_rate, groups.posted_rate.mean())
    np.testing.assert_allclose(stats.total_lb, groups.valid_lb.sum(min_count=1), equal_nan=True)
    np.testing.assert_array_equal(stats.distinct_miles, groups.distance.nunique())
    for name in ["equipment", "daily", "monthly", "monthly_route", "routes", "pickup",
                 "delivery", "monthly_pickup", "monthly_delivery", "weekday", "distance", "city_pairs"]:
        frame = table(name)
        assert frame.trips.sum() == len(source) and frame.valid_weights.sum() == valid.sum()
        np.testing.assert_allclose(frame.trips @ frame.mean_rate, source.posted_rate.sum())
    for name in ["weight", "weight_distance"]:
        assert table(name).trips.sum() == valid.sum()
    assert len(table("routes")) == 4014 and len(table("location_audit")) == 64
    files = sorted((OUT / "charts").glob("*.png"))
    assert len(files) == 22
    for image_file in files:
        with Image.open(image_file) as picture:
            assert picture.size == (1920, 1080)
            picture.verify()
    assert (OUT / "freight_eda.pdf").read_bytes().rstrip().endswith(b"%%EOF")
    html = (OUT / "route_explorer.html").read_text(encoding="utf-8")
    assert html.count("TR-") == len(source)
    assert not any(x in html for x in ["__LOADS__", "__PLACES__", "__SHAPES__"])
    print(f"Verified {len(ledger):,} trips, {len(stats):,} route-equipment totals, "
          f"{len(files)} HD charts and offline outputs.")


if __name__ == "__main__":
    verify()
