import json, pathlib, datetime
import numpy as np
import pandas as pd
from importlib import import_module

def run():
    import os
    from optional_models import kronos_forecast
    result={"generated_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"quotes":{},"analysis":{},"engines":{}}
    for name in ["talib","arch","xgboost","lightgbm","catboost","vectorbt"]:
        try:
            import_module(name)
            result["engines"][name]="installed_not_run"
        except Exception as e:
            result["engines"][name]="unavailable: "+type(e).__name__
    try:
        import MetaTrader5 as mt
        if not mt.initialize(): raise RuntimeError("MT5 initialization failed")
        account=mt.account_info()
        if account is None or account.trade_mode != mt.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("Demo account required")
        for symbol in ["EURUSD","GBPUSD","XAUUSD"]:
            try:
                mt.symbol_select(symbol,True)
                tick=mt.symbol_info_tick(symbol)
                if tick is None: raise RuntimeError("No quote")
                result["quotes"][symbol]={"bid":tick.bid,"ask":tick.ask,"time":datetime.datetime.fromtimestamp(tick.time,datetime.timezone.utc).isoformat()}
                frames={}
                for label,tf in [("M5",mt.TIMEFRAME_M5),("M15",mt.TIMEFRAME_M15),("H1",mt.TIMEFRAME_H1)]:
                    rates=mt.copy_rates_from_pos(symbol,tf,1,1000)
                    if rates is None or len(rates)<200: continue
                    df=pd.DataFrame(rates).sort_values("time")
                    close=df.close.to_numpy(dtype=float)
                    row={"closed_bar_time":int(df.time.iloc[-1]),"signal":"BEKLE"}
                    try:
                        import talib
                        row.update(rsi=float(talib.RSI(close)[-1]),ema20=float(talib.EMA(close,20)[-1]),ema50=float(talib.EMA(close,50)[-1]),atr=float(talib.ATR(df.high.to_numpy(float),df.low.to_numpy(float),close)[-1]))
                        result["engines"]["talib"]="executed"
                    except Exception as e: row["technical_error"]=type(e).__name__
                    row["structure"]={"prior_20_high":float(df.high.iloc[-21:-1].max()),"prior_20_low":float(df.low.iloc[-21:-1].min()),"bullish_fvg":bool(df.low.iloc[-1]>df.high.iloc[-3]),"bearish_fvg":bool(df.high.iloc[-1]<df.low.iloc[-3])}
                    if label=="M5":
                        try:
                            from arch import arch_model
                            fit=arch_model(np.diff(np.log(close))*100,vol="Garch",p=1,q=1).fit(disp="off")
                            row["garch_variance"]=float(fit.forecast(horizon=1).variance.iloc[-1,0])
                            result["engines"]["arch"]="executed"
                        except Exception as e: row["garch_error"]=type(e).__name__
                        features=pd.DataFrame({"ret":df.close.pct_change(),"momentum":df.close.pct_change(5),"range":(df.high-df.low)/df.close})
                        target=(df.close.shift(-1)>df.close).astype(int)
                        x=features.iloc[5:-1]; y=target.iloc[5:-1]; split=int(len(x)*.8)
                        for name,cls,kwargs in [("xgboost","XGBClassifier",{"n_estimators":50,"max_depth":3,"n_jobs":1}),("lightgbm","LGBMClassifier",{"n_estimators":50,"verbosity":-1,"n_jobs":1}),("catboost","CatBoostClassifier",{"iterations":50,"depth":3,"verbose":False,"thread_count":1})]:
                            try:
                                model=getattr(import_module(name),cls)(**kwargs)
                                model.fit(x.iloc[:split-1],y.iloc[:split-1])
                                pred=model.predict(x.iloc[split:]).reshape(-1)
                                row[name]={"holdout_accuracy":float(np.mean(pred==y.iloc[split:].to_numpy())),"test_size":len(pred)}
                                result["engines"][name]="executed"
                            except Exception as e: row[name]={"error":type(e).__name__}
                        try:
                            import vectorbt as vbt
                            c=df.close.iloc[split:].reset_index(drop=True)
                            fast=c.rolling(20).mean(); slow=c.rolling(50).mean()
                            entries=(fast>slow)&(fast.shift(1)<=slow.shift(1))
                            exits=(fast<slow)&(fast.shift(1)>=slow.shift(1))
                            pf=vbt.Portfolio.from_signals(c,entries.shift(1,fill_value=False),exits.shift(1,fill_value=False),fees=.0002,slippage=.0001,freq="5min")
                            row["vectorbt"]={"return":float(pf.total_return()),"trades":int(pf.trades.count()),"cost_assumption":"illustrative, not broker verified"}
                            result["engines"]["vectorbt"]="executed"
                        except Exception as e: row["vectorbt"]={"error":type(e).__name__}
                    if label=="M5" and os.getenv("AXIORETH_KRONOS")=="1":
                        try:
                            row["kronos"]=kronos_forecast(df)
                            result["engines"]["Kronos"]="executed"
                        except Exception as e: row["kronos"]={"error":type(e).__name__}
                    frames[label]=row
                result["analysis"][symbol]=frames
            except Exception as e: result["analysis"][symbol]={"error":str(e)}
    except Exception as e: result["mt5_error"]=str(e)
    finally:
        if "mt" in locals(): mt.shutdown()
    result["engines"].setdefault("Kronos","not_configured")
    result["engines"]["TradingAgents"]="not_configured"
    result["news"]="not_verified"
    pathlib.Path("market.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": run()
