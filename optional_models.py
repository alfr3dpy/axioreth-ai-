import os,sys,pathlib
import pandas as pd
def kronos_forecast(df):
    root=pathlib.Path(os.environ["KRONOS_PATH"]).resolve()
    sys.path.insert(0,str(root))
    from model import Kronos,KronosTokenizer,KronosPredictor
    tokenizer=KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model=Kronos.from_pretrained("NeoQuasar/Kronos-small")
    predictor=KronosPredictor(model,tokenizer,max_context=512,device="cpu")
    bars=df.tail(400).reset_index(drop=True)
    times=pd.to_datetime(bars.time,unit="s")
    future=pd.Series(pd.date_range(times.iloc[-1]+pd.Timedelta(minutes=5),periods=3,freq="5min"))
    pred=predictor.predict(df=bars[["open","high","low","close"]],x_timestamp=times,y_timestamp=future,pred_len=3,T=1.0,top_p=.9,sample_count=1)
    return {"research_only":True,"forecast_close":[float(x) for x in pred.close],"timestamps":[x.isoformat() for x in future]}
