import os, datetime, time, requests, numpy as np, talib
import threading
_lock=threading.Lock()
_cache=None
_cached_at=0
_last_request=0
_block_until=0
def scan(progress=None):
    global _cache,_cached_at
    with _lock:
        if _cache is not None and time.monotonic()-_cached_at<300:
            return _cache
        _cache=_scan(progress)
        _cached_at=time.monotonic()
        return _cache
def _scan(progress=None):
    global _last_request,_block_until
    out=[]
    for symbol,ticker in [('EURUSD','EURUSD=X'),('GBPUSD','GBPUSD=X'),('XAUUSD','XAU/USD')]:
        base=dict(symbol=symbol,status='BEKLE')
        try:
            key=os.environ.get('TWELVE_DATA_API_KEY')
            if not key: raise ValueError('Render TWELVE_DATA_API_KEY eksik')
            frames={}
            for interval in ('5m',):
                seconds={'5m':300,'15m':900,'60m':3600}[interval]
                if time.monotonic()<_block_until: raise ValueError('API kota sınırı: 5 dakika sonra tekrar deneyin')
                time.sleep(max(0,9-(time.monotonic()-_last_request)))
                _last_request=time.monotonic()
                try:
                    res=requests.get('https://api.twelvedata.com/time_series',params={'symbol':symbol[:3]+'/'+symbol[3:],'interval':{'5m':'5min','15m':'15min','60m':'1h'}[interval],'outputsize':600,'timezone':'UTC','apikey':key},timeout=10)
                    a=res.json()
                except requests.RequestException:
                    raise ValueError('Twelve Data bağlantı hatası') from None
                if res.status_code==429 or str(a.get('code'))=='429':
                    _block_until=time.monotonic()+300
                    raise ValueError('Twelve Data kota sınırı (429); hesap kotasını kontrol edin')
                if 'values' not in a: raise ValueError('Twelve Data veri erişimi başarısız: '+str(a.get('code','unknown')))
                rows=[]
                for q in reversed(a['values']):
                    t=datetime.datetime.fromisoformat(q['datetime']).replace(tzinfo=datetime.timezone.utc).timestamp()
                    if t+seconds<=time.time(): rows.append((t,float(q['close']),float(q['high']),float(q['low'])))
                if len(rows)<100 or time.time()-rows[-1][0]>seconds*3: raise ValueError('Stale or insufficient candles')
                frames[interval]=np.array(rows,dtype=float)
            t,c,h,l=frames['5m'].T
            atr=talib.ATR(h,l,c,14); ema=talib.EMA(c,20); rsi=talib.RSI(c,14)
            base.update(reference=float(c[-1]),atr=float(atr[-1]),timestamp=int(t[-1]),rsi=float(rsi[-1]))
            # Aggregate closed M5 bars into complete UTC M15 and H1 candles.
            trends=[]
            details={}
            for seconds in (300,900,3600):
                groups={}
                for stamp,close,high,low in frames['5m']:
                    bucket=int(stamp)//seconds*seconds
                    groups.setdefault(bucket,[]).append((stamp,close))
                closes=np.array([v[-1][1] for k,v in sorted(groups.items()) if len(v)==seconds//300 and k+seconds<=time.time()])
                if len(closes)<21: raise ValueError('Üst zaman dilimi için yeterli kapalı mum yok')
                delta=float(closes[-1]-talib.EMA(closes,20)[-1])
                trends.append(delta)
                details[str(seconds)]=dict(rsi=float(talib.RSI(closes,14)[-1]),trend='BUY' if delta>0 else 'SELL' if delta<0 else 'NEUTRAL')
            base['timeframes']=details
            base['support']=float(np.min(l[-20:-1]))
            base['resistance']=float(np.max(h[-20:-1]))
            base['bullish_fvg']=bool(l[-1]>h[-3])
            base['bearish_fvg']=bool(h[-1]<l[-3])
            side='BUY' if min(trends)>0 and 50<rsi[-1]<70 else 'SELL' if max(trends)<0 and 30<rsi[-1]<50 else None
            base.update(status='ARAŞTIRMA' if side else 'BEKLE',direction=side,reason='Teknik ön tarama; XM spread, haber ve bağımsız model teyidi yok. Emir değil.')
            if side:
                entry=float(c[-1]); distance=float(atr[-1])*1.5
                sign=1 if side=='BUY' else -1
                base['research_plan']=dict(entry=entry,stop=entry-sign*distance,targets=[entry+sign*distance*k for k in (1,2,3)],risk_reward=[1,2,3],execution='NOT_VERIFIED',confidence=None)
            out.append(base)
        except Exception as e:
            base.update(reason=str(e)[:180])
            out.append(base)
        if progress: progress(list(out))
    return out
