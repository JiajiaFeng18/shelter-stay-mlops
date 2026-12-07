"""Generate the provisioned Grafana dashboard: python monitoring/grafana/make_dashboard.py monitoring/grafana/dashboards/shelter_monitoring.json"""
import json, sys

DS = {"type": "prometheus", "uid": "prometheus"}
panels, pid, y = [], 0, 0

def nid():
    global pid; pid += 1; return pid

def row(title):
    global y
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})
    y += 1

def target(expr, legend="", instant=False, fmt="time_series", ref="A"):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": not instant,
         "instant": instant}
    if fmt != "time_series":
        t["format"] = fmt
    return t

def panel(kind, title, targets, x, w, h, desc="", unit=None, options=None, field=None, transformations=None):
    defaults = {"unit": unit} if unit else {}
    if field:
        defaults.update(field)
    p = {"type": kind, "title": title, "description": desc, "id": nid(), "datasource": DS,
         "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": targets,
         "fieldConfig": {"defaults": defaults, "overrides": []}, "options": options or {}}
    if transformations:
        p["transformations"] = transformations
    panels.append(p)
    return p

def thresholds(*steps):
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for v, c in steps]}

STAT = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        "colorMode": "background", "graphMode": "none", "textMode": "value_and_name"}
TS = {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
      "tooltip": {"mode": "multi", "sort": "desc"}}
W5 = "[2m]"

# ---------------- Service health
row("Service health")
panel("stat", "API up", [target('up{job="shelter-api"}', "api", instant=True)], 0, 4, 4,
      "1 when Prometheus can scrape the API", options=STAT,
      field={"mappings": [{"type": "value", "options": {"0": {"text": "DOWN"}, "1": {"text": "UP"}}}],
             "thresholds": thresholds((None, "red"), (1, "green"))})
panel("stat", "Model served", [target("shelter_model_info", "v{{version}} ({{semver}})", instant=True)],
      4, 5, 4, "Registry version and semver tag loaded from models:/shelter-stay-risk@champion",
      options={**STAT, "textMode": "name", "colorMode": "none"})
panel("stat", "Records scored (2 min)", [target(f"sum(increase(shelter_records_scored_total{W5}))", "scored", instant=True)],
      9, 5, 4, options={**STAT, "colorMode": "none"}, unit="short", field={"decimals": 0})
panel("stat", "Records rejected (2 min)", [target(f"sum(increase(shelter_records_rejected_any_total{W5}))", "rejected", instant=True)],
      14, 5, 4, "422 responses from input validation", options=STAT, unit="short",
      field={"decimals": 0, "thresholds": thresholds((None, "green"), (1, "orange"))})
panel("stat", "p95 latency by endpoint (5 min)", [target(
      'histogram_quantile(0.95, sum by (le, endpoint) (rate(shelter_http_request_seconds_bucket{endpoint=~"/predict.*|/watchlist"}[5m])))', "{{endpoint}}", instant=True)],
      19, 5, 4, options=STAT, unit="s", field={"thresholds": thresholds((None, "green"), (0.5, "red"))})
y += 4
panel("timeseries", "Requests per second by endpoint and status",
      [target("sum by (endpoint, status) (rate(shelter_http_requests_total[1m]))", "{{endpoint}} {{status}}")],
      0, 12, 7, options=TS, unit="reqps")
panel("timeseries", "Records per second: scored vs rejected",
      [target("sum(rate(shelter_records_scored_total[1m]))", "scored"),
       target("sum(rate(shelter_records_rejected_any_total[1m]))", "rejected", ref="B")],
      12, 12, 7, options=TS, unit="short")
y += 7

# ---------------- Input quality
row("Input quality (live, from the API)")
panel("timeseries", "Rejected records by field (per minute)",
      [target("sum by (field, reason) (increase(shelter_records_rejected_total[1m]))", "{{field}}: {{reason}}")],
      0, 8, 8, "Which fields failed validation. Out-of-range ages and invalid sex values land here.",
      options=TS, unit="short")
panel("timeseries", "Unseen category share (2 min)",
      [target(f"sum by (feature) (increase(shelter_feature_unseen_total{W5})) / scalar(clamp_min(sum(increase(shelter_records_scored_total{W5})), 1))", "{{feature}}")],
      8, 8, 8, "Share of scored records with a category value the model never saw in training. Alert above 5% for intake_type, intake_condition and sex.",
      options=TS, unit="percentunit",
      field={"custom": {"thresholdsStyle": {"mode": "line"}}, "thresholds": thresholds((None, "green"), (0.05, "red"))})
panel("timeseries", "Missing value share (2 min)",
      [target(f"sum by (feature) (increase(shelter_feature_missing_total{W5})) / scalar(clamp_min(sum(increase(shelter_records_scored_total{W5})), 1))", "{{feature}}")],
      16, 8, 8, "Share of scored records where the field was empty. A dropped column shows as 100%.",
      options=TS, unit="percentunit",
      field={"custom": {"thresholdsStyle": {"mode": "line"}}, "thresholds": thresholds((None, "green"), (0.5, "red"))})
y += 8
panel("timeseries", "Mean age_days of scored intakes (2 min)",
      [target(f"sum(increase(shelter_age_days_sum{W5})) / clamp_min(sum(increase(shelter_age_days_count{W5})), 1)", "mean age (days)")],
      0, 8, 7, options=TS, unit="d")
panel("bargauge", "age_days distribution (2 min)",
      [target(f"sum by (le) (increase(shelter_age_days_bucket{W5}))", "{{le}}", instant=True, fmt="heatmap")],
      8, 8, 7, "Cumulative-bucket counts converted to a histogram",
      options={"displayMode": "basic", "orientation": "horizontal", "showUnfilled": True,
               "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}, unit="short")
panel("bargauge", "intake_condition values (2 min)",
      [target(f'sum by (value) (increase(shelter_intake_category_total{{feature="intake_condition"}}{W5}))', "{{value}}", instant=True)],
      16, 8, 7, "__unseen__ = values absent from the training data",
      options={"displayMode": "basic", "orientation": "horizontal", "showUnfilled": True,
               "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}, unit="short")
y += 7

# ---------------- Model output
row("Model output")
panel("timeseries", "Mean risk score (2 min) vs clean-test reference 0.222",
      [target(f"sum(increase(shelter_risk_score_sum{W5})) / clamp_min(sum(increase(shelter_risk_score_count{W5})), 1)", "mean risk score"),
       target("vector(0.222)", "reference", ref="B")],
      0, 12, 7, options=TS, unit="none", field={"min": 0, "max": 0.6, "decimals": 3})
panel("bargauge", "Risk score distribution (2 min)",
      [target(f"sum by (le) (increase(shelter_risk_score_bucket{W5}))", "{{le}}", instant=True, fmt="heatmap")],
      12, 12, 7, options={"displayMode": "gradient", "orientation": "vertical", "showUnfilled": True,
                          "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}, unit="short")
y += 7

# ---------------- Batch monitoring
row("Drift and backfilled performance (monitoring job, by dataset)")
BAR = {"displayMode": "gradient", "orientation": "horizontal", "showUnfilled": True,
       "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}
panel("bargauge", "Share of inputs drifted (Evidently)", [target("shelter_monitor_drift_share", "{{dataset}}", instant=True)],
      0, 8, 7, "Alert at 30% or more", options=BAR, unit="percentunit",
      field={"min": 0, "max": 1, "thresholds": thresholds((None, "green"), (0.3, "red"))})
panel("bargauge", "PR-AUC on backfilled labels", [target("shelter_monitor_pr_auc", "{{dataset}}", instant=True)],
      8, 8, 7, "Reference 0.469 on the clean test set; alert below 0.40", options=BAR, unit="none",
      field={"min": 0, "max": 0.6, "decimals": 3, "thresholds": thresholds((None, "red"), (0.40, "green"))})
panel("bargauge", "Recall at top 20% on backfilled labels", [target("shelter_monitor_recall_at_20", "{{dataset}}", instant=True)],
      16, 8, 7, "Reference 35.1%; alert below 30%", options=BAR, unit="percentunit",
      field={"min": 0, "max": 0.5, "thresholds": thresholds((None, "red"), (0.30, "green"))})
y += 7
panel("table", "Evidently drift score per column",
      [target("shelter_monitor_column_drift_score", "", instant=True, fmt="table")],
      0, 14, 9, "Wasserstein distance (numeric) or Jensen-Shannon distance (categorical); 0.1 or more counts as drift",
      options={"showHeader": True, "cellHeight": "sm"}, field={"decimals": 3},
      transformations=[
          {"id": "groupingToMatrix", "options": {"columnField": "dataset", "rowField": "column", "valueField": "Value"}}])
panel("table", "Firing alerts",
      [target('ALERTS{alertstate="firing"}', "", instant=True, fmt="table")],
      14, 10, 9, "Prometheus alert rules (monitoring/prometheus/alert_rules.yml)",
      options={"showHeader": True, "cellHeight": "sm"},
      transformations=[{"id": "organize", "options": {
          "excludeByName": {"Time": True, "Value": True, "__name__": True, "alertstate": True, "instance": True, "job": True},
          "indexByName": {"alertname": 0, "severity": 1, "dataset": 2, "feature": 3}}}])
y += 9

dashboard = {
    "uid": "shelter-stay-monitoring", "title": "Shelter Stay Risk: Model Monitoring",
    "description": "Group 7 ADSP 32021. Live API metrics, input quality, score distribution, Evidently drift and backfilled performance.",
    "tags": ["mlops", "shelter"], "timezone": "browser", "editable": True, "schemaVersion": 39,
    "time": {"from": "now-30m", "to": "now"}, "refresh": "5s", "panels": panels,
    "templating": {"list": []}, "annotations": {"list": []}, "version": 1,
}
json.dump(dashboard, open(sys.argv[1], "w"), indent=2)
print(len(panels), "panels")
