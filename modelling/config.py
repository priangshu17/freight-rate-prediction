"""Fixed, staged screen. Settings are shared between horizons and market scenarios."""
SEED=2025
STAGES={
    "A":[(fam,"rpm","square","1") for fam in ("linear","numpy","extra","hist")],
    "B":[("linear","rpm","huber","1"),("linear","log","huber","1"),
         ("linear","rpm","absolute","1"),("linear","price","huber","1"),
         ("numpy","rpm","huber","1"),("numpy","log","huber","1"),
         ("hist","rpm","absolute","1"),("hist","log","square","1"),
         ("hist","price","square","1"),("hist","log","absolute","1")],
}
HIST=dict(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,max_bins=128,
          learning_rate=.08,l2_regularization=1.,early_stopping=False,random_state=SEED)
EXTRA=dict(n_estimators=64,min_samples_leaf=10,max_features=.7,n_jobs=1,random_state=SEED)

# Weekday is part of every design except basic. F5 adds interactions to the M1 main effect.
PATHS=("basic","","1","12","123","1234","12345","13","14","15")
STAGES["C"]=[("linear","log","huber",path) for path in PATHS]
STAGES["A"]+=[(name,"rpm","square","1") for name in ("cat","lgb","xgb")]
STAGES["native"]=[(name+"-native","rpm","square","1") for name in ("cat","lgb","xgb","hist")]
STAGES["robust"]=[(fam,t,"huber","1") for fam in ("cat","lgb") for t in ("rpm","log")]
STAGES["robust"]+=[("xgb","rpm","absolute","1"),("xgb","log","square","1")]
STAGES["mix"]=[("linear",t,"huber",path) for t in ("rpm","log") for path in ("135","13","15")]
STAGES["catcheck"]=[("cat","rpm","square",path) for path in ("","12","123","1234","12345","14")]
STAGES["catcheck"]+=[("cat","price","square","1"),("cat","log","square","1"),("cat","rpm","absolute","1")]
TIME_STAGES=["A","B","native","robust","C","mix","catcheck"]
FINAL=[("linear","log","huber","135"),("linear","rpm","huber","135"),
       ("linear","log","huber","14"),("cat","rpm","square","1")]
STAGES["D"]=FINAL


def key(config):
    family,target,loss,features=config
    return f"{family}_{target}_{loss}_{features or 'weekday'}"
