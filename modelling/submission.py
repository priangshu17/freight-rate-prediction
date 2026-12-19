"""Approved submission models. Train from the four supplied CSVs."""
from datetime import datetime
from importlib.metadata import version
from time import perf_counter
import platform
import shutil
from .final import ROOT, DATA, INPUTS, COORDS, CONFIG, PRIMARY, labelled, atomic_csv, write_json
from .features import Blocks
from .models import fit
from .revised import calendar_features
from catboost import CatBoostRegressor
from score import validate_predictions, validate_december
import numpy as np
import pandas as pd

OUT=ROOT/"outputs/approved_submission"
CAT=dict(iterations=160,depth=6,learning_rate=.08,l2_leaf_reg=3.,random_strength=1.,
         bootstrap_type="Bernoulli",subsample=1.,loss_function="MAE",random_seed=2025,
         thread_count=2,allow_writing_files=False,verbose=False)


def predict(train, inputs, restricted):
    fields=INPUTS if restricted else INPUTS+COORDS+["market_index"]
    assert list(inputs)==fields and inputs.date.min()>train.date.max()
    t=perf_counter()
    # Only the labelled partition defines imputation, category support, clusters and frequencies.
    x,z=Blocks(train,inputs,restricted).design("1" if restricted else "135",int(not restricted))
    origin=train.date.min()
    x=x.join(calendar_features(train.date,origin))
    z=z.join(calendar_features(inputs.date,origin))
    assert x.columns.equals(z.columns)
    matrices_ready=perf_counter()
    if restricted:
        model=CatBoostRegressor(**CAT)
        model.fit(x.to_numpy(),(train.posted_rate/train.distance).to_numpy())
        fit_done=perf_counter()
        result=model.predict(z.to_numpy())*inputs.distance.to_numpy()
    else:
        estimate,_=fit(CONFIG[PRIMARY],train,x,z)
        fit_done=perf_counter()
        result=estimate(z.to_numpy(),inputs.distance.to_numpy())
    end=perf_counter()
    assert np.isfinite(result).all() and (result>0).all()
    return result,dict(fields=fields,features=list(x),origin=str(origin.date()),train_n=len(x),
        n=len(z),preprocess_s=matrices_ready-t,fit_s=fit_done-matrices_ready,predict_s=end-fit_done,
        config=CAT if restricted else dict(target="log_rpm",delta=.1,ridge=1,groups="135",market=True),
        quarter_window=30,quarter_power=1,elapsed_days_scale=100,spatial_seed=2025)


def main():
    train=labelled()
    val=pd.read_csv(DATA/"validation.csv",parse_dates=["date"])
    template=pd.read_csv(DATA/"validation_predictions_template.csv")
    path=DATA/"december_chart_inputs.csv"
    chart=pd.read_csv(path)
    blank=ROOT/"outputs/final/verification/original_december_chart_inputs.csv"
    if blank.exists():
        original=pd.read_csv(blank)
        assert original.predicted_rate.isna().all()
        pd.testing.assert_frame_equal(chart.drop(columns="predicted_rate"),original.drop(columns="predicted_rate"))
    assert list(chart)==["pickup","delivery","distance","equipment","weight","date","predicted_rate"]
    assert set(val.load_id)==set(template.load_id) and not set(val.load_id)&set(train.load_id)
    run=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup=run/"before_replacement"
    backup.mkdir(parents=True)
    for file in [ROOT/"validation_predictions.csv",path,ROOT/"scorer_results/candidate_december.png"]:
        if file.exists():shutil.copy2(file,backup/file.name)
    six=chart[INPUTS].copy()
    six["date"]=pd.to_datetime(six.date)
    rates,primary=predict(train,val[INPUTS+COORDS+["market_index"]],False)
    december,restricted=predict(train,six,True)
    pred=template[["load_id"]].merge(val[["load_id"]].assign(predicted_rate=rates),validate="one_to_one",on="load_id")
    assert pred.load_id.equals(template.load_id)
    chart["predicted_rate"]=december
    validate_predictions(pred)
    validate_december(chart)
    atomic_csv(pred,run/"validation_predictions.csv")
    atomic_csv(chart,run/"december_chart_inputs.csv")
    write_json(run/"metadata.json",dict(primary=primary,restricted=restricted,python=platform.python_version(),
        versions={k:version(k) for k in ["pandas","numpy","catboost","scipy","matplotlib"]}))
    atomic_csv(pred,ROOT/"validation_predictions.csv")
    atomic_csv(chart,path)
    print(run)


if __name__=="__main__":main()
