"""Interactive demo: pick a game situation and see the predicted run/pass probabilities.

Setup (once):       pip install streamlit
Run (repo root):    streamlit run src/demo.py
Custom folders:     streamlit run src/demo.py -- data results      (same DATA, OUT order as the other scripts)

Needs data/features.parquet, which build_features.py writes (python src/build_features.py data data,
or python run_all.py --only rich). That file already has the project's play filter: regular season,
run/pass plays, known offense, team names normalized (OAK->LV, SD->LAC, STL->LA).

Models follow compare_models.py: tune the number of XGBoost trees by early stopping on 2023
(train 2016-2022), refit on 2016-2023, test on 2024-2025. Same XGBoost settings as the other scripts.
  situation : the 8 situation features
  team      : + offense team (one-hot)
  formation : + shotgun / no-huddle
The first launch trains and saves the models to results/demo_models/ (a few minutes);
later launches load them instantly. Delete that folder to retrain.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
MODELS = OUT / "demo_models"
SEED = 445

NUM = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
       "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
FORM = ["shotgun", "no_huddle"]
SPECS = {"situation": (NUM, False), "team": (NUM, True), "formation": (NUM + FORM, False)}  # (columns, team one-hot)
NAMES = list(SPECS)
LABELS = {"situation": "Situation only", "team": "Situation + team",
          "formation": "Situation + shotgun/no-huddle"}


def load_features():
    path = DATA / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/build_features.py data data")
    return pd.read_parquet(path, columns=NUM + FORM + ["posteam", "season", "target"])


def pre(cols, team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols)]
    if team:
        t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam"]))
    return ColumnTransformer(t)


def xgb_clf(n_trees=None):
    return xgb.XGBClassifier(n_estimators=n_trees or 2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                             random_state=SEED, n_jobs=-1,
                             early_stopping_rounds=None if n_trees else 50)


def train_all(df=None, log=print):
    df = load_features() if df is None else df
    tr1, va = df[df.season <= 2022], df[df.season == 2023]       # tune
    tr2, te = df[df.season <= 2023], df[df.season >= 2024]       # final fit / test
    MODELS.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, (cols, team) in SPECS.items():
        allc = cols + (["posteam"] if team else [])
        P = pre(cols, team).fit(tr1[allc])
        clf = xgb_clf()
        clf.fit(P.transform(tr1[allc]), tr1.target, eval_set=[(P.transform(va[allc]), va.target)], verbose=False)
        n = clf.best_iteration + 1
        P = pre(cols, team).fit(tr2[allc])
        clf = xgb_clf(n)
        clf.fit(P.transform(tr2[allc]), tr2.target)
        p = clf.predict_proba(P.transform(te[allc]))[:, 1]
        metrics[name] = {"accuracy": float(accuracy_score(te.target, p >= 0.5)),
                         "log_loss": float(log_loss(te.target, p)), "trees": int(n)}
        joblib.dump({"pre": P, "clf": clf, "cols": allc}, MODELS / f"{name}.joblib")
        log(f"{name}: {n} trees, test acc={metrics[name]['accuracy']:.4f} ll={metrics[name]['log_loss']:.4f}")
    pass_rate = tr2.target.mean()
    meta = {"teams": sorted(df[df.season == df.season.max()].posteam.unique()),
            "metrics": metrics, "n_test": int(len(te)),
            "majority_accuracy": float(accuracy_score(te.target, np.full(len(te), int(pass_rate >= 0.5))))}
    (MODELS / "meta.json").write_text(json.dumps(meta))


def load_models():
    if not (MODELS / "meta.json").exists():
        train_all()
    meta = json.loads((MODELS / "meta.json").read_text())
    return {n: joblib.load(MODELS / f"{n}.joblib") for n in NAMES}, meta


def predict(models, name, rows):
    """P(pass) for a list of row dicts."""
    m = models[name]
    return m["clf"].predict_proba(m["pre"].transform(pd.DataFrame(rows)[m["cols"]]))[:, 1]


def field_position(yardline_100):
    return f"opponent's {yardline_100}" if yardline_100 <= 50 else f"own {100 - yardline_100}"


def main():
    import streamlit as st

    st.set_page_config(page_title="NFL play predictor", page_icon="🏈")
    st.title("🏈 NFL play predictor")
    st.caption("Pick a game situation. XGBoost models trained on 2016–2023 regular-season plays "
               "estimate the chance the offense passes.")

    if not (MODELS / "meta.json").exists() and not (DATA / "features.parquet").exists():
        st.error(f"Missing {DATA / 'features.parquet'}. Build it first: `python src/build_features.py data data` "
                 "(or `python run_all.py --only rich`).")
        st.stop()

    get_models = st.cache_resource(
        show_spinner="Training models on 2016–2023 (first launch only, a few minutes)...")(load_models)
    models, meta = get_models()
    teams = meta["teams"]

    # ---- inputs ----
    c1, c2 = st.columns(2)
    with c1:
        team = st.selectbox("Offense", ["Any team"] + teams)
        down = st.radio("Down", [1, 2, 3, 4], horizontal=True)
        yardline = st.slider("Yards from opponent's end zone", 1, 99, 75)
        st.caption(f"Ball on the {field_position(yardline)} yard line")
        ydstogo = min(st.slider("Yards to go", 1, 30, 10), yardline)  # can't need more yards than remain
        diff = st.slider("Score differential (positive = offense ahead)", -35, 35, 0)
    with c2:
        qtr_label = st.select_slider("Quarter", options=["1", "2", "3", "4", "OT"], value="1")
        qtr = 5 if qtr_label == "OT" else int(qtr_label)
        mins = st.slider("Minutes left in quarter", 0, 15, 10)
        secs = st.slider("Seconds", 0, 59, 0, disabled=(mins == 15))
        in_quarter = min(900, mins * 60 + (0 if mins == 15 else secs))
        game_secs = min(600, in_quarter) if qtr == 5 else (4 - qtr) * 900 + in_quarter
        to_off = st.slider("Offense timeouts left", 0, 3, 3)
        to_def = st.slider("Defense timeouts left", 0, 3, 3)
        formation = st.radio("Formation (if you know it)", ["Not known", "Shotgun", "Under center"], horizontal=True)
        no_huddle = st.checkbox("No huddle", disabled=(formation == "Not known"))

    if down == 4:
        st.info("The models only learned from run and pass plays, so on 4th down this is the prediction "
                "*given that the team goes for it* (not punt or field goal).")

    row = dict(down=down, ydstogo=ydstogo, yardline_100=yardline, qtr=qtr,
               game_seconds_remaining=game_secs, score_differential=diff,
               posteam_timeouts_remaining=to_off, defteam_timeouts_remaining=to_def,
               posteam=team, shotgun=0, no_huddle=0)

    if formation != "Not known":
        name = "formation"
        row.update(shotgun=int(formation == "Shotgun"), no_huddle=int(no_huddle))
    elif team != "Any team":
        name = "team"
    else:
        name = "situation"

    # ---- prediction ----
    p = float(predict(models, name, [row])[0])
    st.divider()
    st.subheader(f"Predicted play: {'PASS' if p >= 0.5 else 'RUN'}")
    m1, m2 = st.columns(2)
    m1.metric("Pass", f"{p:.0%}")
    m2.metric("Run", f"{1 - p:.0%}")
    st.progress(p)
    met = meta["metrics"][name]
    st.caption(f"Model: {LABELS[name]}. On held-out 2024–25 plays it is right {met['accuracy']:.1%} of the time "
               f"(always guessing the majority play: {meta['majority_accuracy']:.1%}).")

    # ---- what each model says ----
    with st.expander("Compare models for this situation"):
        labels, out = ["Situation only"], [predict(models, "situation", [row])[0]]
        if team != "Any team":
            labels.append(f"+ team ({team})")
            out.append(predict(models, "team", [row])[0])
        nh = int(no_huddle) if formation != "Not known" else 0
        for lab, sg in [("+ shotgun", 1), ("+ under center", 0)]:
            labels.append(lab)
            out.append(predict(models, "formation", [dict(row, shotgun=sg, no_huddle=nh)])[0])
        st.dataframe(pd.DataFrame({"Model": labels, "P(pass)": [f"{x:.0%}" for x in out]}), hide_index=True)
        st.caption("Team barely changes the answer; shotgun changes it a lot. That matches the project's "
                   "finding that formation is the one pre-snap signal that meaningfully helps.")

    # ---- sensitivity ----
    with st.expander("How the call changes with yards to go"):
        ys = list(range(1, min(20, yardline) + 1))
        probs = predict(models, name, [dict(row, ydstogo=y) for y in ys])
        st.line_chart(pd.DataFrame({"P(pass)": probs}, index=pd.Index(ys, name="Yards to go")))

    with st.sidebar:
        st.header("Held-out accuracy")
        st.caption(f"Trained on 2016–2023, tested on 2024–2025 ({meta['n_test']:,} plays)")
        st.dataframe(pd.DataFrame({
            "Model": [LABELS[n] for n in NAMES],
            "Accuracy": [f"{meta['metrics'][n]['accuracy']:.1%}" for n in NAMES],
            "Log loss": [f"{meta['metrics'][n]['log_loss']:.3f}" for n in NAMES],
        }), hide_index=True)


if __name__ == "__main__":
    main()
