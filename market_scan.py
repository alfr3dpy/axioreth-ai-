import time, requests, numpy as np, talib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from arch import arch_model
import pandas as pd
import vectorbt as vbt
def scan():
    out=[]
    for symbol,ticker in [('EURUSD','EURUSD=X'),('GBPUSD','GBPUSD=X'),('XAUUSD','GC=F')]:
        try:
            if symbol=='XAUUSD':
                out.append(dict(symbol=symbol,status='BEKLE',reason='Spot gold feed required; futures are not XM spot quotes')); continue
            frames={}
            for interval in ('5m','15m','60m'):
                res=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/'+ticker,params={'interval':interval,'range':'5d'},headers={'User-Agent':'Mozilla/5.0'},timeout=10)
                res.raise_for_status()
                a=res.json()['chart']['result'][0]; q=a['indicators']['quote'][0]
                seconds={'5m':300,'15m':900,'60m':3600}[interval]
                rows=[(t,c,h,l) for t,c,h,l in zip(a['timestamp'],q['close'],q['high'],q['low']) if None not in (c,h,l) and t+seconds<=time.time()]
                if len(rows)<100 or time.time()-rows[-1][0]>seconds*3: raise ValueError('Stale or insufficient candles')
                frames[interval]=np.array(rows,dtype=float)
            t,c,h,l=frames['5m'].T
            atr=talib.ATR(h,l,c,14); ema=talib.EMA(c,20); rsi=talib.RSI(c,14)
            X=np.column_stack((c/ema-1,rsi/100,atr/c))
            y=(c[1:]>c[:-1]).astype(int); valid=np.isfinite(X[:-1]).all(axis=1)
            train=X[:-1][valid]; labels=y[valid]; split=int(len(train)*.8)
            probs=[]; scores=[]
            for model in (XGBClassifier(n_estimators=20,max_depth=2,n_jobs=1),LGBMClassifier(n_estimators=20,max_depth=2,n_jobs=1,verbosity=-1)):
                model.fit(train[:split],labels[:split]); scores.append(float(model.score(train[split:],labels[split:]))); probs.append(float(model.predict_proba(X[-1:])[0,1]))
            returns=np.diff(np.log(c))*100
            vol=float(arch_model(returns,p=1,q=1,rescale=False).fit(disp='off').forecast(horizon=1).variance.iloc[-1,0])**.5
            s=pd.Series(c)
            above=pd.Series(c>ema)
            pf=vbt.Portfolio.from_signals(s,above.shift(1,fill_value=False), (~above).shift(1,fill_value=False),fees=.0001)
            backtest=float(pf.total_return())
            trends=[float(z[-1,1]-talib.EMA(z[:,1],20)[-1]) for z in frames.values()]
            side='BUY' if min(probs)>.6 and min(trends)>0 else 'SELL' if max(probs)<.4 and max(trends)<0 else None
            out.append(dict(symbol=symbol,status='ARAŞTIRMA' if side and min(scores)>.55 and backtest>0 and np.isfinite(vol) else 'BEKLE',direction=side if min(scores)>.55 and backtest>0 and np.isfinite(vol) else None,reference=float(c[-1]),atr=float(atr[-1]),timestamp=int(t[-1]),holdout_accuracy=scores,garch_volatility_pct=vol,illustrative_backtest_return=backtest,reason='Indicative Yahoo candles; XM spread, news and executable quote not verified. No order.'))
        except Exception as e: out.append(dict(symbol=symbol,status='BEKLE',reason=str(e)[:180]))
    return out
