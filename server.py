import os, json, subprocess, sys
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
@app.get("/api/signals")
def signals():
    from market_scan import scan
    return jsonify(mode="demo research", signals=scan())
if __name__=="__main__":
    app.run(host="0.0.0.0",port=int(os.environ.get("PORT",10000)))
