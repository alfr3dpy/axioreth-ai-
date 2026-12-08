import os, subprocess, sys, json
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
common="import numpy as np; import pandas as pd; rng=np.random.default_rng(42); x=100+np.cumsum(rng.normal(0,1,160)); X=np.column_stack([x[:-1],np.diff(x,prepend=x[0])[:-1]]); y=(np.diff(x)>0).astype(int); "
tests={
"TA-Lib":"import talib; assert np.isfinite(talib.RSI(x)[-1])",
"ARCH":"from arch import arch_model; m=arch_model(np.diff(x),p=1,q=1).fit(disp='off'); assert np.isfinite(m.conditional_volatility[-1])",
"XGBoost":"from xgboost import XGBClassifier; m=XGBClassifier(n_estimators=5,n_jobs=1,max_depth=2).fit(X[:120],y[:120]); assert len(m.predict(X[120:]))==39",
"LightGBM":"from lightgbm import LGBMClassifier; m=LGBMClassifier(n_estimators=5,n_jobs=1,verbosity=-1).fit(X[:120],y[:120]); assert len(m.predict(X[120:]))==39",
"VectorBT":"import vectorbt as vbt; s=pd.Series(x); p=vbt.Portfolio.from_signals(s,s>s.rolling(5).mean(),s<s.rolling(5).mean()); assert np.isfinite(p.total_return())"
}
results={}
for name,code in tests.items():
    try:
        p=subprocess.run([sys.executable,"-c",common+code],capture_output=True,text=True,timeout=180)
        results[name]={"passed":p.returncode==0,"detail":p.stderr[-500:] if p.returncode else "Synthetic smoke test passed"}
    except Exception as e: results[name]={"passed":False,"detail":str(e)}
    print(name,results[name],flush=True)
with open("test-results.json","w") as f: json.dump({"data":"synthetic","results":results},f)
