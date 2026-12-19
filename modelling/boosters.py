"""Fixed external booster definitions. Native contrasts avoid target encoding."""
import numpy as np
import pandas as pd
from .config import SEED,HIST


def native_encoder(columns,kind):
    # Recover category IDs from training-defined indicator columns, with -1 for unseen.
    groups=[np.flatnonzero(columns.str.startswith(k+"_")) for k in ("pickup","delivery","equipment","weekday")]
    used=np.concatenate(groups)
    keep=np.setdiff1d(np.arange(len(columns)),used)
    assert max(map(len,groups))<=128 and min(map(len,groups))>0
    def convert(x):
        frame=pd.DataFrame(x[:,keep],columns=[f"x{i}" for i in range(len(keep))])
        for j,ids in enumerate(groups):
            k=f"c{j}"
            u=x[:,ids]
            code=np.where(u.max(axis=1)==0,-1,u.argmax(axis=1))
            if kind=="cat":frame[k]=code.astype(str)
            elif kind=="lgb":frame[k]=code.astype("int32")
            else:frame[k]=pd.Categorical.from_codes(code,categories=list(range(len(ids))))
        return frame
    return convert,[f"c{i}" for i in range(len(groups))]


def external(family,loss,columns):
    kind=family.split("-")[0]
    convert,cats=(native_encoder(columns,kind) if family.endswith("-native") else (lambda x:x,[]))
    params={}
    if kind=="cat":
        from catboost import CatBoostRegressor
        obj={"square":"RMSE","absolute":"MAE","huber":"Huber:delta=0.1"}[loss]
        model=CatBoostRegressor(iterations=160,depth=6,learning_rate=.08,l2_leaf_reg=3,
            loss_function=obj,random_seed=SEED,thread_count=1,verbose=False,allow_writing_files=False,
            one_hot_max_size=128,cat_features=cats or None,boosting_type="Plain")
    elif kind=="lgb":
        from lightgbm import LGBMRegressor
        obj={"square":"regression","absolute":"regression_l1","huber":"huber"}[loss]
        model=LGBMRegressor(objective=obj,alpha=.1,n_estimators=120,num_leaves=15,learning_rate=.08,
            min_child_samples=30,reg_lambda=1,verbosity=-1,n_jobs=1,random_state=SEED,deterministic=True,force_col_wise=True)
        if cats:params["categorical_feature"]=cats
        else:convert=lambda x:pd.DataFrame(x,columns=[f"x{i}" for i in range(x.shape[1])])
    elif kind=="xgb":
        from xgboost import XGBRegressor
        assert loss!="huber"
        model=XGBRegressor(objective="reg:squarederror" if loss=="square" else "reg:absoluteerror",
            n_estimators=120,max_depth=5,learning_rate=.08,tree_method="hist",min_child_weight=30,
            reg_lambda=1,n_jobs=1,random_state=SEED,enable_categorical=bool(cats))
    elif kind=="hist":
        from sklearn.ensemble import HistGradientBoostingRegressor
        model=HistGradientBoostingRegressor(loss="squared_error" if loss=="square" else "absolute_error",categorical_features="from_dtype",**HIST)
    else:raise ValueError(family)
    return model,convert,params
