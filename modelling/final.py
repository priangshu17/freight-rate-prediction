"""Retrain the two frozen models and produce the two company prediction files."""
from pathlib import Path
from time import perf_counter
import json
import platform
import shutil
from importlib.metadata import version
from . import ROOT
import numpy as np
import pandas as pd
from backtest import INPUTS
from weight_geo import COORDS, points
from .features import Blocks
from .models import fit
from score import validate_predictions, validate_december

DATA=ROOT/"data"
RESULT=ROOT/"outputs"/"final"
PRIMARY="linear_log_huber_135_M1"
DECEMBER="numpy_rpm_square_1_M0"
CONFIG={PRIMARY:("linear","log","huber","135"),DECEMBER:("numpy","rpm","square","1")}


def destination(section,name):
    folder=RESULT/section
    folder.mkdir(parents=True,exist_ok=True)
    return folder/name


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")


def labelled():
    fields=["load_id",*INPUTS,*COORDS,"market_index","posted_rate"]
    data=pd.read_csv(DATA/"train_test.csv",usecols=fields,parse_dates=["date"])
    assert len(data)==48000 and data.load_id.is_unique and data.posted_rate.gt(0).all()
    assert data.distance.gt(0).all() and data.date.dt.year.eq(2025).all()
    assert set(data.date.dt.month)==set(range(1,11))
    return data.sort_values(["date","load_id"]).reset_index(drop=True)


def forecast(train,future,name,stage):
    indexed=name==PRIMARY
    inputs=INPUTS+(COORDS+["market_index"] if indexed else [])
    assert list(future)==inputs and train.date.max()<future.date.min()
    start=perf_counter()
    design=Blocks(train,future,restricted=not indexed)
    X,Z=design.design(CONFIG[name][-1],int(indexed))
    prep=perf_counter()-start
    predict,log=fit(CONFIG[name],train,X,Z)
    start=perf_counter()
    values=predict(Z.to_numpy(),future.distance)
    predict_s=perf_counter()-start
    assert np.isfinite(values).all() and (values>0).all()
    artifact=f"{stage}_{name}"
    write_json(destination("model_artifacts",artifact+".json"),dict(model=name,config=CONFIG[name],
         inputs=inputs,feature_names=X.columns.tolist(),train_n=len(train),predict_n=len(future),
         train_min=str(train.date.min().date()),train_max=str(train.date.max().date()),seed=2025,
         prep_seconds=prep,prediction_seconds=None if log["fused"] else predict_s,**log))
    if indexed:
        pd.DataFrame(dict(feature=X.columns,coefficient=predict.coefficients)).to_csv(
            destination("model_artifacts",artifact+"_coefficients.csv"),index=False)
    return values


def atomic_csv(df,path):
    temporary=path.with_suffix(".pending.csv")
    df.to_csv(temporary,index=False)
    temporary.replace(path)


def main():
    train=labelled()
    val=pd.read_csv(DATA/"validation.csv",parse_dates=["date"])
    template=pd.read_csv(DATA/"validation_predictions_template.csv")
    chart_path=DATA/"december_chart_inputs.csv"
    chart=pd.read_csv(chart_path)
    backup=destination("verification","original_december_chart_inputs.csv")
    if not backup.exists():
        if chart.predicted_rate.notna().any():raise ValueError("Original blank December backup required")
        shutil.copyfile(chart_path,backup)
    original=pd.read_csv(backup)
    pd.testing.assert_frame_equal(original.drop(columns="predicted_rate"),chart.drop(columns="predicted_rate"))
    assert original.predicted_rate.isna().all() and list(original)==list(chart)
    assert len(val)==len(template)==12000 and set(val.load_id)==set(template.load_id)
    assert not set(val.load_id)&set(train.load_id)
    val["predicted_rate"]=forecast(train,val[INPUTS+COORDS+["market_index"]],PRIMARY,"final")
    submission=template[["load_id"]].merge(val[["load_id","predicted_rate"]],on="load_id",validate="one_to_one",sort=False)
    assert submission.load_id.equals(template.load_id)
    validate_predictions(submission)
    six=chart[INPUTS].copy()
    six["date"]=pd.to_datetime(six.date)
    chart["predicted_rate"]=forecast(train,six,DECEMBER,"final")
    validate_december(chart)
    atomic_csv(submission,ROOT/"validation_predictions.csv")
    atomic_csv(chart,chart_path)
    chart.to_csv(destination("predictions","december_predictions.csv"),index=False)
    points(train).to_csv(destination("model_artifacts","city_coordinates.csv"),index=False)
    # Predictor-only snapshot reproduces fitted encodings, scales, frequencies and clusters.
    train[INPUTS+COORDS+["market_index"]].to_pickle(destination("model_artifacts","training_predictors.pkl.gz"))
    write_json(destination("verification","environment.json"),dict(python=platform.python_version(),
        packages={k:version(k) for k in ["numpy","pandas","scipy","matplotlib"]}))
    from .final_metrics import distributions
    distributions(train,val,chart)
    print(f"Trained on {len(train):,} loads. Wrote {len(submission):,} validation and {len(chart)} December predictions.")


if __name__=="__main__":
    main()
