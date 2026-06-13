"""
MVP scoring service for the collision-risk dashboard.

Trains the LRP-anchored correction model (alpha=0.25) on a CDM file and emits a
ranked per-event risk JSON that the frontend renders directly.

Usage:
    python score_events.py "path/to/train_data.csv" -o events.json
    python score_events.py "path/to/train_data.csv" --score "path/to/test_data.csv" -o events.json
"""
import argparse, json, datetime
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingRegressor

HR = -6.0
ALPHA = 0.25            # the dose that at least ties LRP in cross-validation
MODEL_NAME = "lrp+0.25*correction"

def _slope(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float); m = np.isfinite(t) & np.isfinite(y)
    if m.sum() < 2 or np.ptp(t[m]) == 0: return 0.0
    return float(np.polyfit(t[m], y[m], 1)[0])
def _curve(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float); m = np.isfinite(t) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(t[m]) == 0: return 0.0
    return float(np.polyfit(t[m], y[m], 2)[0])

def build(path):
    """Returns (feature_df, display_df). display_df holds raw values for the UI."""
    df = pd.read_csv(path).sort_values(["event_id","time_to_tca"], ascending=[True,False])
    df["relpos"] = np.sqrt(df.relative_position_r**2+df.relative_position_t**2+df.relative_position_n**2)
    df["relvel"] = np.sqrt(df.relative_velocity_r**2+df.relative_velocity_t**2+df.relative_velocity_n**2)
    df["cov_vol"] = df["t_position_covariance_det"].abs()+df["c_position_covariance_det"].abs()
    feats, disp = [], []
    for eid, g in df.groupby("event_id"):
        if len(g) < 2: continue
        label = g["risk"].iloc[-1]; h = g.iloc[:-1]; t = h["time_to_tca"].values
        f = {"event_id":eid,"y":label,"n_cdms":len(h),"lrp":h["risk"].iloc[-1],
             "risk_mean":h["risk"].mean(),"risk_max":h["risk"].max(),"risk_min":h["risk"].min(),
             "risk_std":h["risk"].std() if len(h)>1 else 0.0,
             "risk_slope":_slope(t,h["risk"].values),"risk_delta":h["risk"].iloc[-1]-h["risk"].iloc[0],
             "miss_last":h["miss_distance"].iloc[-1],"miss_min":h["miss_distance"].min(),
             "miss_slope":_slope(t,h["miss_distance"].values),"miss_curve":_curve(t,h["miss_distance"].values),
             "relpos_last":h["relpos"].iloc[-1],"relpos_min":h["relpos"].min(),"relpos_slope":_slope(t,h["relpos"].values),
             "relvel_last":h["relvel"].iloc[-1],"relspeed":h["relative_speed"].iloc[-1],
             "maha_last":h["mahalanobis_distance"].iloc[-1],"maha_min":h["mahalanobis_distance"].min(),
             "maha_slope":_slope(t,h["mahalanobis_distance"].values),
             "covvol_last":np.log1p(h["cov_vol"].iloc[-1]),"covvol_slope":_slope(t,np.log1p(h["cov_vol"].values)),
             "last_tca":h["time_to_tca"].iloc[-1],"obs_span":h["time_to_tca"].iloc[0]-h["time_to_tca"].iloc[-1]}
        ot = str(g["c_object_type"].iloc[-1])
        for o in ["DEBRIS","PAYLOAD","ROCKET BODY","UNKNOWN","TBA"]:
            f["obj_"+o.replace(" ","_")] = int(ot == o)
        feats.append(f)
        disp.append({"event_id":int(eid),"time_to_tca_days":round(float(h["time_to_tca"].iloc[-1]),3),
                     "n_cdms":int(len(h)),"miss_distance_m":round(float(h["miss_distance"].iloc[-1]),1),
                     "relative_speed_m_s":round(float(h["relative_speed"].iloc[-1]),1),
                     "mahalanobis_distance":round(float(h["mahalanobis_distance"].iloc[-1]),3),
                     "chaser_object_type":ot})
    F = pd.DataFrame(feats).replace([np.inf,-np.inf],np.nan)
    F = F.fillna(F.median(numeric_only=True))
    num = F.select_dtypes(include=[np.number]).columns
    F[num] = F[num].clip(-3.4e38,3.4e38)
    return F, pd.DataFrame(disp)

def score(train_path, score_path=None):
    Ftr, _ = build(train_path)
    feat = [c for c in Ftr.columns if c not in ("event_id","y")]
    reg = GradientBoostingRegressor(loss="huber", random_state=0).fit(Ftr[feat], Ftr.y - Ftr.lrp)
    Fsc, disp = build(score_path) if score_path else (Ftr, build(train_path)[1])
    pred = Fsc["lrp"].values + ALPHA * reg.predict(Fsc[feat])
    out = disp.copy()
    out["predicted_risk"] = np.round(pred, 3)
    out["collision_probability"] = [float(f"{10**r:.3e}") for r in pred]
    out["risk_level"] = np.where(pred >= HR, "high", "low")
    out = out.sort_values("predicted_risk", ascending=False).reset_index(drop=True)
    out["rank"] = out.index + 1
    return out

def to_contract(out):
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "threshold_high_risk": HR,
        "score_meaning": "predicted_risk is log10(probability of collision); screening/triage score, not a certified Pc",
        "summary": {
            "total_events": int(len(out)),
            "high_risk_count": int((out.risk_level == "high").sum()),
            "max_predicted_risk": float(out.predicted_risk.max()),
        },
        "events": [
            {"event_id":int(r["event_id"]),"rank":int(r["rank"]),
             "predicted_risk":float(r["predicted_risk"]),
             "collision_probability":float(r["collision_probability"]),
             "risk_level":r["risk_level"],
             "time_to_tca_days":float(r["time_to_tca_days"]),"n_cdms":int(r["n_cdms"]),
             "key_features":{"miss_distance_m":float(r["miss_distance_m"]),
                             "relative_speed_m_s":float(r["relative_speed_m_s"]),
                             "mahalanobis_distance":float(r["mahalanobis_distance"]),
                             "chaser_object_type":r["chaser_object_type"]}}
            for r in out.to_dict("records")
        ],
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("--score", default=None)
    ap.add_argument("-o","--out", default="events.json")
    a = ap.parse_args()
    contract = to_contract(score(a.train, a.score))
    with open(a.out,"w") as fh: json.dump(contract, fh, indent=2)
    s = contract["summary"]
    print(f"wrote {a.out}: {s['total_events']} events, "
          f"{s['high_risk_count']} high-risk, max risk {s['max_predicted_risk']}")
