"""Estimate associations for Los Angeles-area short-term rental listings.

Run: python analyze.py --data data --out rerun --bootstrap 500
The analysis uses one listing per host and reports all seven exploratory
features for the rating and recorded Superhost comparisons.
"""
import argparse
import hashlib
import json
import platform
import warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

FEATURES = ["varying", "coffee", "lock", "crib", "sleep", "entry", "brewer"]
LABELS = ["Date-varying minimum stay", "Coffee supplied", "Smart lock",
          "Travel crib always on site", "Shades + extra bedding",
          "Private entrance + self check-in", "Coffee maker / espresso machine"]
BASE_NUM = ["accommodates", "bedrooms", "hosts_time_as_host_years",
            "portfolio", "minimum_nights", "amenity_count"]
BASE_CAT = ["area", "room_type", "property"]
warnings.filterwarnings("error", category=ConvergenceWarning)

def write_json(value, path):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item()), encoding="utf-8")

def read_data(data, out):
    names = {"listings":"listings (1).csv(2).gz",
             "duplicate":"listings (2).csv(2).gz",
             "calendar":"calendar.csv(3).gz", "reviews":"reviews.csv(3).gz"}
    manifest = []
    for role,name in names.items():
        path = data/name
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                h.update(block)
        manifest.append({"role":role,"file":name,"sha256":h.hexdigest(),"bytes":path.stat().st_size})
    assert manifest[0]["sha256"] == manifest[1]["sha256"]
    # The duplicate export is audited but never appended.
    d = pd.read_csv(data/names["listings"], low_memory=False)
    assert d.id.is_unique and d.host_id.notna().all()
    assert d.host_is_superhost.isin(["t","f"]).all()
    assert d.groupby("host_id").host_is_superhost.nunique().eq(1).all()
    d = d.sort_values(["host_id","id"]).reset_index(drop=True)
    d["badge"] = d.host_is_superhost.eq("t").astype(int)
    d["portfolio"] = d.groupby("host_id").id.transform("size")
    amenities = d.amenities.map(json.loads)
    assert amenities.map(lambda x:isinstance(x,list)).all()
    d["amenity_count"] = amenities.map(len)
    for feature,label in {"coffee":"Coffee","lock":"Smart lock",
                          "crib":"Pack ’n play/Travel crib - always at the listing"}.items():
        d[feature] = amenities.map(lambda x:int(label in x))
    d["sleep"] = amenities.map(lambda x:int({"Room-darkening shades","Extra pillows and blankets"} <= set(x)))
    d["entry"] = amenities.map(lambda x:int({"Private entrance","Self check-in"} <= set(x)))
    d["brewer"] = amenities.map(lambda x:int(any("coffee maker" in v.lower() or "espresso machine" in v.lower() for v in x)))
    inventory = Counter(v for row in amenities for v in set(row))
    pd.DataFrame(inventory.most_common(),columns=["exact_amenity_string","listing_n"]).to_csv(out/"amenity_inventory.csv",index=False)
    parts = []
    calendar_rows = 0
    # Minimum nights is a booking rule. Availability is not interpreted as stays.
    for c in pd.read_csv(data/names["calendar"],usecols=["listing_id","minimum_nights"],chunksize=500000):
        calendar_rows += len(c)
        parts.append(c.groupby("listing_id").minimum_nights.agg(["count","min","max"]))
    cal = pd.concat(parts).groupby(level=0).agg({"count":"sum","min":"min","max":"max"})
    d["calendar_n"] = d.id.map(cal["count"]).fillna(0)
    d["varying"] = d.id.map(cal["max"]).gt(d.id.map(cal["min"])).astype(int)
    end = pd.Timestamp(d.last_scraped.max())
    start = end-pd.Timedelta(days=365)
    groups = list(d.groupby("host_id",sort=True).indices.values())
    rng = np.random.default_rng(1741)
    selected = d.iloc[[g[rng.integers(len(g))] for g in groups]].copy()
    s = selected.loc[selected.calendar_n.ge(300)].copy().reset_index(drop=True)

    # Count dated review events, including reviews with missing comment text.
    # Keep a separate nonempty-text count to reproduce the original review screen.
    review_parts = []
    n_reviews = 0
    review_ids = []
    invalid_dates = 0
    for c in pd.read_csv(data/names["reviews"],usecols=["id","listing_id","date","comments"],chunksize=150000):
        n_reviews += len(c)
        review_ids.append(c.id.to_numpy())
        dates = pd.to_datetime(c.date,errors="coerce")
        invalid_dates += dates.isna().sum()
        r = c.loc[dates.between(start,end)].copy()
        r["recent_reviews"] = 1
        r["recent_text_reviews"] = r.comments.fillna("").str.strip().ne("").astype(int)
        review_parts.append(r.groupby("listing_id")[["recent_reviews","recent_text_reviews"]].sum())
    assert pd.Index(np.concatenate(review_ids)).is_unique
    assert invalid_dates == 0
    counts = pd.concat(review_parts).groupby(level=0).sum()
    for field in ["recent_reviews","recent_text_reviews"]:
        d[field] = d.id.map(counts[field]).fillna(0).astype(int)
        s[field] = s.id.map(counts[field]).fillna(0).astype(int)
    # A second host-activity proxy includes reviews across the observed portfolio.
    all_host_counts = d.groupby("host_id").recent_reviews.sum()
    s["host_recent_reviews"] = s.host_id.map(all_host_counts)
    s["rating"] = pd.to_numeric(s.review_scores_rating,errors="coerce")
    assert s.rating.dropna().between(0,5).all()
    assert s.number_of_reviews.notna().all()
    # An unrated listing remains missing for the high-rating outcome.
    s["high_rating"] = np.where(s.rating.notna(),s.rating.ge(4.8).astype(float),np.nan)
    s["log_recent"] = np.log1p(s.recent_reviews)
    s["log_host_recent"] = np.log1p(s.host_recent_reviews)
    s["log_lifetime"] = np.log1p(s.number_of_reviews)
    bins = [-1,0,4,9,19,49,np.inf]
    s["activity_band"] = pd.cut(s.recent_reviews,bins,labels=["0","1–4","5–9","10–19","20–49","50+"],right=True).astype(str)
    missing_fields = BASE_NUM+["rating","number_of_reviews","host_response_rate","host_acceptance_rate","host_since","room_type","property_type","neighbourhood_cleansed"]
    audit = {"source":manifest,"listing_n":len(d),"host_n":d.host_id.nunique(),
             "badge_hosts":int(d.drop_duplicates("host_id").badge.sum()),"badge_listings":int(d.badge.sum()),
             "calendar_rows":calendar_rows,"review_rows":n_reviews,"exact_amenity_strings":len(inventory),
             "sample_n":len(s),"calendar_excluded":len(selected)-len(s),
             "date_start":str(start.date()),"date_end":str(end.date()),
             "selected_missing":s[missing_fields].isna().sum().to_dict(),
             "selected_recent_vs_ltm_mismatches":int(s.recent_reviews.ne(s.number_of_reviews_ltm).sum()),
             "selected_rating_without_reviews":int((s.rating.notna()&s.number_of_reviews.eq(0)).sum()),
             "versions":{"python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,
                         "scipy":scipy.__version__,"sklearn":sklearn.__version__}}
    assert len(s)==20912 and s.badge.sum()==7213
    assert (s.recent_text_reviews.ge(5)).sum()==7112
    s.to_csv(out/"analysis_sample.csv",index=False)
    write_json(audit,out/"audit.json")
    return s,audit

def summaries(s,out):
    rows=[]
    for badge,g in s.groupby("badge"):
        rows.append({"group":"Superhosts" if badge else "Other hosts","n":len(g),
                     "recent_median":g.recent_reviews.median(),"recent_q1":g.recent_reviews.quantile(.25),
                     "recent_q3":g.recent_reviews.quantile(.75),"recent_mean":g.recent_reviews.mean(),
                     "zero_recent_pct":100*g.recent_reviews.eq(0).mean(),
                     "recent_atleast5_pct":100*g.recent_reviews.ge(5).mean(),
                     "nonempty_atleast5_pct":100*g.recent_text_reviews.ge(5).mean(),
                     "host_recent_median":g.host_recent_reviews.median(),
                     "host_zero_recent_pct":100*g.host_recent_reviews.eq(0).mean(),
                     "tenure_median":g.hosts_time_as_host_years.median(),
                     "portfolio_median":g.portfolio.median(),"portfolio_mean":g.portfolio.mean(),
                     "single_listing_pct":100*g.portfolio.eq(1).mean(),
                     "lifetime_review_median":g.number_of_reviews.median(),
                     "rating_missing_pct":100*g.rating.isna().mean(),
                     "rating_median":g.rating.median()})
    pd.DataFrame(rows).to_csv(out/"host_comparison.csv",index=False)
    bands = s.groupby(["activity_band","badge"],observed=True).size().unstack(fill_value=0).reindex(["0","1–4","5–9","10–19","20–49","50+"])
    bands.columns=["other_n","superhost_n"]
    bands["superhost_pct"] = 100*bands.superhost_n/(bands.other_n+bands.superhost_n)
    bands.to_csv(out/"activity_bands.csv")
    supports=[]
    for f,label in zip(FEATURES,LABELS):
        for name,g in [("All hosts",s),("Recent >=5",s[s.recent_reviews.ge(5)]),
                       ("Rating main",s[s.recent_reviews.ge(5)&s.number_of_reviews.ge(10)&s.rating.notna()])]:
            yes = g[f].eq(1)
            supports.append({"sample":name,"feature":label,"n":len(g),"yes_n":int(yes.sum()),
                             "super_yes":int(g.loc[yes,"badge"].sum()),"other_yes":int((1-g.loc[yes,"badge"]).sum()),
                             "yes_badge_pct":100*g.loc[yes,"badge"].mean(),"no_badge_pct":100*g.loc[~yes,"badge"].mean(),
                             "yes_high_rating_n":int(g.loc[yes,"high_rating"].sum()),
                             "yes_low_rating_n":int(g.loc[yes,"high_rating"].eq(0).sum()),
                             "yes_recent_median":g.loc[yes,"recent_reviews"].median(),
                             "no_recent_median":g.loc[~yes,"recent_reviews"].median()})
    pd.DataFrame(supports).to_csv(out/"feature_support.csv",index=False)

def analyze_model(s,reference,out,name,outcome="badge",activity=False,lifetime=False,host_activity=False,bootstrap=0,seed=20261125):
    # Keep the same top-category vocabulary across analyses for comparability.
    frame=s.copy().reset_index(drop=True)
    neighbourhoods=reference.neighbourhood_cleansed.value_counts().head(30).index
    properties=reference.property_type.value_counts().head(15).index
    frame["area"]=frame.neighbourhood_cleansed.where(frame.neighbourhood_cleansed.isin(neighbourhoods),"Other")
    frame["property"]=frame.property_type.where(frame.property_type.isin(properties),"Other")
    cats=BASE_CAT+(["activity_band"] if activity else [])
    nums=FEATURES+BASE_NUM+(["log_recent"] if activity else [])+(["log_lifetime"] if lifetime else [])+(["log_host_recent"] if host_activity else [])
    encoder=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=20),cats),
                               ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),nums)])
    x=encoder.fit_transform(frame[cats+nums])
    y=frame[outcome].astype(int).to_numpy()
    assert len(np.unique(y))==2 and frame.host_id.is_unique
    def fit(a,b):
        return LogisticRegression(C=1,max_iter=3000,tol=1e-7).fit(a,b)
    model=fit(x,y)
    scales=encoder.named_transformers_["num"].named_steps["standardscaler"].scale_[:len(FEATURES)]
    values=frame[FEATURES].to_numpy()
    def contrasts(m):
        score=m.decision_function(x)[:,None]
        slopes=m.coef_[0][-len(nums):][:len(FEATURES)]/scales
        return 100*(expit(score+slopes*(1-values))-expit(score-slopes*values)).mean(axis=0)
    point=contrasts(model)
    # Verify the algebraic shortcut against explicit transformed predictions.
    for j,f in enumerate(FEATURES):
        yes=frame.copy();no=frame.copy();yes[f]=1;no[f]=0
        direct=100*(model.predict_proba(encoder.transform(yes[cats+nums]))[:,1]-model.predict_proba(encoder.transform(no[cats+nums]))[:,1]).mean()
        assert abs(direct-point[j])<1e-9
    rows=[]
    for j,f in enumerate(FEATURES):
        yes=frame[f].eq(1)
        rows.append({"model":name,"outcome":outcome,"n":len(frame),"positive_n":int(y.sum()),
                     "feature":f,"label":LABELS[j],"yes_n":int(yes.sum()),
                     "raw_pp":100*(frame.loc[yes,outcome].mean()-frame.loc[~yes,outcome].mean()),
                     "adjusted_pp":point[j],"ci_low":None,"ci_high":None})
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    print(name,len(frame),int(y.sum()),dict(zip(FEATURES,np.round(point,3))),flush=True)
    # Resample host rows and refit coefficients. Encoding, imputation and scaling
    # remain fixed; contrasts are evaluated on the original analysis cohort.
    if bootstrap:
        rng=np.random.default_rng(seed)
        draws=[]
        for b in range(bootstrap):
            ix=rng.integers(len(y),size=len(y))
            draws.append(contrasts(fit(x[ix],y[ix])))
            if (b+1)%200==0:print(name,"bootstrap",b+1,flush=True)
        draws=np.asarray(draws)
        low,high=np.percentile(draws,[2.5,97.5],axis=0)
        np.save(out/(name+"_bootstrap.npy"),draws)
        for j,row in enumerate(rows):
            row["ci_low"]=low[j];row["ci_high"]=high[j]
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    return rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--out",type=Path,default=Path("rerun"))
    parser.add_argument("--bootstrap",type=int,default=500)
    parser.add_argument("--resume",action="store_true",help="Reuse the audited sample within this run.")
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.resume:
        s=pd.read_csv(out/"analysis_sample.csv",low_memory=False);audit=json.loads((out/"audit.json").read_text())
    else:
        s,audit=read_data(args.data,out)
    summaries(s,out)
    active=s[s.recent_reviews.ge(5)]
    rated=active[active.number_of_reviews.ge(10)&active.rating.notna()]
    flow=[]
    for label,g in [("All selected hosts",s),("Recent reviews >=5",active),
                    ("Also lifetime reviews >=10",active[active.number_of_reviews.ge(10)]),
                    ("Also rating observed (paired models)",rated)]:
        flow.append({"stage":label,"n":len(g),"superhosts":int(g.badge.sum()),"other_hosts":int((1-g.badge).sum()),
                     "high_rating":int(g.high_rating.eq(1).sum()),"low_rating":int(g.high_rating.eq(0).sum()),
                     "missing_rating":int(g.rating.isna().sum())})
    pd.DataFrame(flow).to_csv(out/"sample_flow.csv",index=False)
    pd.crosstab(rated.badge,rated.high_rating).to_csv(out/"badge_rating_crosstab.csv")
    # Design choices fixed in this script before the new outcome results:
    # 5 recent reviews aligns with the original text screen; 10 lifetime reviews
    # limits extremely thin rating histories. Both are pragmatic choices, checked below.
    configs=[
        ("badge_all",s,dict()),
        ("badge_all_activity",s,dict(activity=True,host_activity=True)),
        ("badge_active_base",active,dict()),
        ("badge_active_activity",active,dict(activity=True,host_activity=True)),
        ("badge_paired",rated,dict(activity=True,host_activity=True,lifetime=True)),
        ("rating_paired",rated,dict(outcome="high_rating",activity=True,host_activity=True,lifetime=True))]
    rows=[]
    for i,(name,g,kw) in enumerate(configs):
        reps = args.bootstrap if name in ["badge_active_activity", "badge_paired", "rating_paired"] else 0
        rows+=analyze_model(g,s,out,name,bootstrap=reps,seed=20261125+i,**kw)
    sensitivity=[]
    for threshold in [10,20]:
        g=s[s.recent_reviews.ge(threshold)]
        sensitivity+=analyze_model(g,s,out,"badge_recent"+str(threshold),activity=True,host_activity=True)
    for lifetime in [20,30]:
        g=active[active.number_of_reviews.ge(lifetime)&active.rating.notna()]
        sensitivity+=analyze_model(g,s,out,"rating_lifetime"+str(lifetime),outcome="high_rating",activity=True,host_activity=True,lifetime=True)
    for recent in [10,20]:
        g=s[s.recent_reviews.ge(recent)&s.number_of_reviews.ge(10)&s.rating.notna()]
        sensitivity+=analyze_model(g,s,out,"rating_recent"+str(recent),outcome="high_rating",activity=True,host_activity=True,lifetime=True)
    pd.DataFrame(rows).to_csv(out/"all_primary_models.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(out/"sensitivity.csv",index=False)
    write_json({"bootstrap_reps":args.bootstrap,"bootstrap_seeds":{"badge_active_activity":20261128,"badge_paired":20261129,"rating_paired":20261130},
                "fixed_encoding_in_bootstrap":True,"feature_order":FEATURES,
                "features":dict(zip(FEATURES,LABELS))},out/"design.json")
    print("COMPLETE",flush=True)

if __name__=="__main__":
    main()
