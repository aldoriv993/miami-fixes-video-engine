#!/usr/bin/env python3
import json, sys, time, urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
ET = ZoneInfo("America/New_York")
BASE = "http://127.0.0.1:8188"
def ts():
    return datetime.now(ET).strftime("%F %T ET")
def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)
def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)
def main():
    wf = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "workflow_api.json"))
    resp = post("/prompt", {"prompt": wf})
    pid = resp["prompt_id"]
    print(f"[{ts()}] submitted prompt_id={pid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(30)
        hist = get(f"/history/{pid}")
        elapsed = int(time.time() - t0)
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            print(f"[{ts()}] finished after {elapsed}s status={status.get('status_str')} completed={status.get('completed')}", flush=True)
            print("outputs:", json.dumps(entry.get("outputs", {}))[:800], flush=True)
            return 0 if status.get("completed") else 2
        q = get("/queue")
        print(f"[{ts()}] running... elapsed={elapsed}s queue_running={len(q.get('queue_running', []))} queue_pending={len(q.get('queue_pending', []))}", flush=True)
if __name__ == "__main__":
    sys.exit(main())
