"""
Case study 2: Clinic no-shows: who misses appointments, does the SMS reminder work,
and whom should staff call first?

Data: 110,527 appointments at public clinics in Vitoria, Brazil (Apr-Jun 2016),
"Medical Appointment No Shows" by Joni Hoppen (Kaggle, CC BY-NC-SA 4.0).

Usage: python analysis.py <KaggleV2-May-2016.csv> <output_dir>
Writes results.json and one {rows, meta} JSON per page dataset.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

# ---------------- clean ----------------
d = pd.read_csv(src)
n_raw = len(d)
d["no_show"] = (d["No-show"] == "Yes").astype(int)
d["sched"] = pd.to_datetime(d.ScheduledDay)
d["appt"] = pd.to_datetime(d.AppointmentDay)
d["lead"] = (d.appt.dt.normalize() - d.sched.dt.normalize()).dt.days
d = d[(d.lead >= 0) & (d.Age >= 0)].copy()          # drop 5 appointments dated before booking, 1 negative age
d["weekday"] = d.appt.dt.day_name()
d["female"] = (d.Gender == "F").astype(int)
d["disab"] = (d.Handcap > 0).astype(int)
d["clinic"] = d.Neighbourhood
LEAD_BINS = [-1, 0, 2, 7, 14, 30, 400]
LEAD_LBL = ["Same day", "1-2 days", "3-7 days", "8-14 days", "15-30 days", "31+ days"]
d["lead_bin"] = pd.cut(d.lead, LEAD_BINS, labels=LEAD_LBL)
AGE_BINS = [-1, 12, 17, 29, 44, 59, 74, 200]
AGE_LBL = ["0-12", "13-17", "18-29", "30-44", "45-59", "60-74", "75+"]
d["age_bin"] = pd.cut(d.Age, AGE_BINS, labels=AGE_LBL)

overall = d.no_show.mean()

# ---------------- operations views ----------------
by_lead = d.groupby("lead_bin", observed=True).no_show.agg(rate="mean", n="size").reset_index()
by_age = d.groupby("age_bin", observed=True).no_show.agg(rate="mean", n="size").reset_index()
clin = d.groupby("clinic").no_show.agg(rate="mean", n="size")
clin = clin[clin.n >= 500]
clinic_spread = dict(n_clinics=int(len(clin)), p10=float(clin.rate.quantile(.1)), p90=float(clin.rate.quantile(.9)))

# ---------------- SMS reminder ----------------
naive = d.groupby("SMS_received").no_show.mean()
sms_min_lead = int(d.loc[d.SMS_received == 1, "lead"].min())
elig = d[d.lead >= sms_min_lead].copy()           # only appointments that could get an SMS
elig_share_sms = float(elig.SMS_received.mean())
strata = (elig.groupby(["lead_bin", "SMS_received"], observed=True).no_show.mean()
          .unstack().rename(columns={0: "no_sms", 1: "sms"}).reset_index())
strata["diff"] = strata.sms - strata.no_sms

# adjusted risk difference: linear probability model, SEs clustered by patient
elig["lead_c"] = elig.lead.clip(upper=90)
m = smf.ols("no_show ~ SMS_received + C(pd.cut(lead_c, [2,4,7,10,14,21,30,45,60,90])) + C(age_bin)"
            " + female + Scholarship + Hipertension + Diabetes + Alcoholism + disab"
            " + C(weekday) + C(clinic)", data=elig).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(elig.PatientId)[0]})
adj = dict(b=float(m.params["SMS_received"]), se=float(m.bse["SMS_received"]))
adj["ci"] = [adj["b"] - 1.96 * adj["se"], adj["b"] + 1.96 * adj["se"]]
base_elig_nosms = float(elig.loc[elig.SMS_received == 0, "no_show"].mean())

# ---------------- prediction ----------------
d = d.sort_values(["appt", "sched"]).reset_index(drop=True)
# patient history known on the appointment day: earlier appointment days only
d["day"] = d.appt.dt.normalize()
g = d.groupby(["PatientId", "day"]).agg(k=("no_show", "size"), ns=("no_show", "sum")).reset_index()
g = g.sort_values(["PatientId", "day"])
g["prior_appts"] = g.groupby("PatientId").k.cumsum() - g.k
g["prior_ns"] = g.groupby("PatientId").ns.cumsum() - g.ns
d = d.merge(g[["PatientId", "day", "prior_appts", "prior_ns"]], on=["PatientId", "day"], how="left")
d["prior_rate"] = np.where(d.prior_appts > 0, d.prior_ns / d.prior_appts.clip(lower=1), -1)

split = pd.Timestamp("2016-06-01", tz="UTC")
tr, te = d[d.appt < split].copy(), d[d.appt >= split].copy()
# clinic no-show rate from training period only (smoothed)
cs = tr.groupby("clinic").no_show.agg(["sum", "size"])
prior_w = 50
cl_rate = (cs["sum"] + prior_w * tr.no_show.mean()) / (cs["size"] + prior_w)
for df_ in (tr, te):
    df_["clinic_rate"] = df_.clinic.map(cl_rate).fillna(tr.no_show.mean())
    df_["wd"] = df_.appt.dt.dayofweek
FEATS = ["lead", "Age", "female", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "disab",
         "SMS_received", "wd", "clinic_rate", "prior_appts", "prior_ns", "prior_rate"]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                    min_samples_leaf=100, l2_regularization=1.0, random_state=0)
gb.fit(tr[FEATS], tr.no_show)
te["p"] = gb.predict_proba(te[FEATS])[:, 1]
lr = LogisticRegression(max_iter=2000).fit(tr[["lead"]].assign(l2=np.log1p(tr.lead)), tr.no_show)
p_lead = lr.predict_proba(te[["lead"]].assign(l2=np.log1p(te.lead)))[:, 1]
auc_gb, auc_lead = roc_auc_score(te.no_show, te.p), roc_auc_score(te.no_show, p_lead)
brier = brier_score_loss(te.no_show, te.p)

# outreach: rank future (not same-day) test appointments by risk
fut = te[te.lead >= 1].copy()
fut = fut.sort_values("p", ascending=False).reset_index(drop=True)
tot_ns = fut.no_show.sum()
gain = []
for pct in range(0, 101, 5):
    k = int(round(len(fut) * pct / 100))
    gain.append(dict(pct_called=pct, pct_noshows_reached=round(100 * fut.no_show.iloc[:k].sum() / tot_ns, 1)))
top20 = next(g_["pct_noshows_reached"] for g_ in gain if g_["pct_called"] == 20)
top20_rate = float(fut.no_show.iloc[: int(round(len(fut) * .2))].mean())

# calibration by decile (all test appointments)
te["dec"] = pd.qcut(te.p, 10, labels=False, duplicates="drop")
calib = te.groupby("dec").agg(pred=("p", "mean"), obs=("no_show", "mean"), n=("p", "size")).reset_index()

res = dict(
    n_raw=n_raw, n=int(len(d)), n_patients=int(d.PatientId.nunique()), n_clinics=int(d.clinic.nunique()),
    first_day=str(d.appt.min().date()), last_day=str(d.appt.max().date()), overall=overall,
    clinic_spread=clinic_spread, naive_sms=naive.to_dict(), sms_min_lead=sms_min_lead,
    elig_n=int(len(elig)), elig_share_sms=elig_share_sms, base_elig_nosms=base_elig_nosms, adj=adj,
    train_n=int(len(tr)), test_n=int(len(te)), fut_n=int(len(fut)), auc_gb=auc_gb, auc_lead=auc_lead,
    brier=brier, top20=top20, top20_rate=top20_rate, fut_rate=float(fut.no_show.mean()),
)
json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
print(by_lead, by_age, strata, calib, sep="\n")

# ---------------- page datasets ----------------
code = open(__file__).read()
meta = [{"label": "analysis.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "KaggleV2-May-2016.csv (Medical Appointment No Shows, Joni Hoppen, Kaggle, CC BY-NC-SA 4.0)"}]
r1 = lambda x: round(100 * x, 1)
sets = {
    "summary": [dict(
        n=res["n"], n_patients=res["n_patients"], n_clinics=res["n_clinics"],
        overall_pct=r1(overall),
        naive_sms_pct=r1(naive[1]), naive_nosms_pct=r1(naive[0]),
        naive_diff_pts=r1(naive[1] - naive[0]),
        sms_min_lead=sms_min_lead,
        adj_pts=r1(adj["b"]), adj_lo_pts=r1(adj["ci"][0]), adj_hi_pts=r1(adj["ci"][1]),
        base_elig_nosms_pct=r1(base_elig_nosms),
        rel_reduction_pct=r1(-adj["b"] / base_elig_nosms),
        auc=round(auc_gb, 2), auc_lead=round(auc_lead, 2),
        top20_reach_pct=top20, top20_rate_pct=r1(top20_rate), fut_rate_pct=r1(res["fut_rate"]),
        same_day_pct=r1(by_lead.loc[by_lead.lead_bin == "Same day", "rate"].iloc[0]),
        late_pct=r1(by_lead.loc[by_lead.lead_bin == "31+ days", "rate"].iloc[0]),
        clinic_p10_pct=r1(clinic_spread["p10"]), clinic_p90_pct=r1(clinic_spread["p90"]),
        n_clinics_500=clinic_spread["n_clinics"],
        test_first="2016-06-01", test_n=res["test_n"], train_n=res["train_n"])],
    "by_lead": [dict(lead=str(r.lead_bin), rate_pct=r1(r.rate), n=int(r.n)) for r in by_lead.itertuples()],
    "by_age": [dict(age=str(r.age_bin), rate_pct=r1(r.rate), n=int(r.n)) for r in by_age.itertuples()],
    "sms_strata": [dict(lead=str(r.lead_bin), no_sms_pct=r1(r.no_sms), sms_pct=r1(r.sms), diff_pts=r1(r.diff))
                   for r in strata.itertuples()],
    "gain": gain,
    "calibration": [dict(decile=int(r.dec) + 1, predicted_pct=r1(r.pred), observed_pct=r1(r.obs), n=int(r.n))
                    for r in calib.itertuples()],
}
for k, rows in sets.items():
    json.dump({"rows": rows, "meta": meta}, open(f"{out}/{k}.json", "w"))
