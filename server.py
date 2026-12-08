import os, json, subprocess, sys, threading, time
from flask import Flask, jsonify, send_from_directory
app=Flask(__name__)
@app.get("/")
def home(): return send_from_directory(".", "index.html")
@app.get("/health")
def health():
    return jsonify(status="online", mode="demo", live_data=False)
@app.get("/api/tests")
def tests():
    try:
        with open("test-results.json") as f: return jsonify(json.load(f))
    except FileNotFoundError: return jsonify(status="not_tested"),503
_lock=threading.Lock()
_running=False
_result=None
_updated=0
def publish(rows):
    global _result
    with _lock:
        _result=rows
    print("DATA_TEST", json.dumps(rows,ensure_ascii=False),flush=True)
def worker():
    global _running,_result,_updated
    try:
        from market_scan import scan
        result=scan(publish)
    except Exception:
        app.logger.exception("Analysis worker failed")
        result=[dict(symbol=s,status="BEKLE",reason="Analiz motoru hatası") for s in ("EURUSD","GBPUSD","XAUUSD")]
    with _lock:
        _result=result
        _updated=time.time()
        _running=False
@app.get("/api/signals")
def signals():
    global _running
    with _lock:
        if not _running and time.time()-_updated>=300:
            _running=True
            threading.Thread(target=worker,daemon=True).start()
        pending=[dict(symbol=s,status="BEKLE",reason="Arka planda analiz sürüyor; 15 saniye sonra kontrol edin") for s in ("EURUSD","GBPUSD","XAUUSD")]
        return jsonify(mode="demo research",running=_running,updated_at=_updated or None,signals=[next((r for r in (_result or []) if r['symbol']==p['symbol']),p) for p in pending])
if __name__=="__main__":
    _running=True
    threading.Thread(target=worker,daemon=True).start()
    app.run(host="0.0.0.0",port=int(os.environ.get("PORT",10000)))
