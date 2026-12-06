"""Post-deploy check against a running API (standard library only, so CI can run it anywhere).

    python scripts/smoke_test.py --url http://127.0.0.1:8000 --wait 120
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

RECORD = dict(source="new", animal_id="smoke-1", intake_time="2025-06-02T10:30:00", age_days=2555,
              intake_type="Stray", intake_condition="Injured", sex="Male", neutered=True,
              breed="Labrador Retriever", color="Black")


def call(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


def wait_until_ready(url, seconds):
    deadline = time.time() + seconds
    while True:
        try:
            status, body = call(url, "/ready")
            if status == 200:
                return body
        except (urllib.error.URLError, ConnectionError):
            body = "not reachable"
        if time.time() > deadline:
            sys.exit(f"API not ready after {seconds}s: {body}")
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait", type=int, default=60)
    args = parser.parse_args()
    url = args.url.rstrip("/")

    print("ready:", wait_until_ready(url, args.wait))
    status, model = call(url, "/model")
    assert status == 200 and model["version"], model
    print("model:", model)

    status, pred = call(url, "/predict", RECORD)
    assert status == 200 and 0 <= pred["risk_score"] <= 1, pred
    print("predict:", pred)

    day = [dict(RECORD, animal_id=f"smoke-{i}", intake_time=f"2025-06-02T{9 + i:02d}:00:00",
                age_days=200 * (i + 1)) for i in range(6)]
    status, wl = call(url, "/watchlist", {"date": "2025-06-02", "intakes": day})
    assert status == 200 and wl["capacity"] == 2 and sum(e["on_watch_list"] for e in wl["ranked"]) == 2, wl
    print("watchlist: capacity", wl["capacity"], "flagged",
          [e["animal_id"] for e in wl["ranked"] if e["on_watch_list"]])

    status, err = call(url, "/predict", dict(RECORD, age_days=-1))
    assert status == 422, (status, err)
    print("bad record rejected with 422")
    print("smoke test passed")


if __name__ == "__main__":
    main()
