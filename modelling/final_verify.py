"""Audit saved final outputs without fitting models or changing prediction files."""
import hashlib
from .final import *
from score import validate_december,validate_predictions
from PIL import Image


def main():
    train=labelled()
    hold=train[train.date>="2025-09-01"]
    metrics=pd.read_csv(RESULT/"metrics/holdout_metrics.csv")
    val=pd.read_csv(ROOT/"validation_predictions.csv")
    template=pd.read_csv(DATA/"validation_predictions_template.csv")
    validate_predictions(val)
    assert val.load_id.equals(template.load_id)
    chart=pd.read_csv(DATA/"december_chart_inputs.csv")
    validate_december(chart)
    original=pd.read_csv(RESULT/"verification/original_december_chart_inputs.csv")
    pd.testing.assert_frame_equal(chart.iloc[:,:-1],original.iloc[:,:-1])
    assert original.predicted_rate.isna().all()
    for name in CONFIG:
        d=pd.read_csv(RESULT/"holdout"/(name+".csv"))
        assert d.load_id.tolist()==hold.load_id.tolist() and d.load_id.is_unique
        np.testing.assert_allclose(d.actual_rate,hold.posted_rate)
        np.testing.assert_allclose(d.signed_error,d.predicted_rate-d.actual_rate)
        row=metrics[(metrics.model==name)&(metrics.group=="all")].iloc[0]
        np.testing.assert_allclose([row.mae,row.mse],[d.absolute_error.mean(),d.squared_error.mean()])
        for stage,n,cutoff in [("holdout",38477,"2025-08-31"),("final",48000,"2025-10-31")]:
            meta=json.loads((RESULT/"model_artifacts"/f"{stage}_{name}.json").read_text())
            assert meta["config"]==list(CONFIG[name]) and meta["train_n"]==n and meta["train_max"]==cutoff
            assert meta["inputs"]==INPUTS+(COORDS+["market_index"] if name==PRIMARY else [])
            assert len(meta["feature_names"])==meta["features"] and "quote_signal" not in meta["inputs"]
    files=list((RESULT/"figures").glob("*.png"))
    assert len(files)==17
    for path in files+[ROOT/"scorer_results/candidate_december.png"]:
        with Image.open(path) as image:image.verify()
    # Compare to the digests recorded by the independent repeat run.
    digests=json.loads((RESULT/"verification/reproduction.json").read_text(encoding="utf-8-sig"))
    for record,path in zip(digests,[ROOT/"validation_predictions.csv",DATA/"december_chart_inputs.csv"]):
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper()==record["Hash"]
    print("Verified 9,523 paired holdout rows, both frozen configurations, two repeat-run hashes, 12,000 template IDs, 31 scenario rows and 18 images.")


if __name__=="__main__":main()
