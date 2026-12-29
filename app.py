import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
from itertools import product
from pathlib import Path

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

st.set_page_config(page_title="RMK AI V3.0", page_icon="🎯", layout="wide")
st.title("🎯 RMK AI V3.0 — Kerala Lottery Research Lab")
st.caption("Historical analysis • Experimental ML • Walk-forward validation")

st.warning(
    "பொறுப்பான பயன்பாடு: லாட்டரி முடிவுகள் சீரற்றவை. இந்த செயலி வரலாற்றுத் தரவை "
    "ஆய்வு செய்து பரிசோதனை மதிப்பீடுகளை வழங்கும்; அடுத்த முடிவை அறியவோ வெற்றியை "
    "உறுதி செய்யவோ முடியாது. பணம் செலவழிக்கும் முடிவுகளுக்கு இதை நம்ப வேண்டாம்."
)

REQUIRED = ["draw_date", "lottery_name", "draw_number", "prize_tier", "number"]
DIGITS = "0123456789"
ALL_NUMBERS = [f"{i:04d}" for i in range(10000)]


def clean_data(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("காணாமல் உள்ள columns: " + ", ".join(missing))
    out = df[REQUIRED].copy()
    out["draw_date"] = pd.to_datetime(out["draw_date"], errors="coerce", dayfirst=True)
    for col in ["lottery_name", "draw_number", "prize_tier"]:
        out[col] = out[col].astype(str).str.strip()
    out["number"] = (
        out["number"].astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.replace(r"\s+", "", regex=True)
        .str.zfill(4)
    )
    invalid = (
        out["draw_date"].isna()
        | ~out["number"].str.fullmatch(r"\d{4}")
        | out["lottery_name"].eq("")
        | out["draw_number"].eq("")
        | out["prize_tier"].eq("")
    )
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} வரிசைகளில் தேதி/4 இலக்க எண்/டிரா/பரிசு விவரம் தவறு.")
    out = out.drop_duplicates()
    return out.sort_values(["draw_date", "lottery_name", "draw_number", "prize_tier"]).reset_index(drop=True)


def digit_frequency(nums):
    c = Counter("".join(nums))
    return pd.DataFrame({"Digit": list(DIGITS), "Count": [c[d] for d in DIGITS]})


def pair_table(nums, start):
    c = Counter(n[start:start+2] for n in nums)
    return pd.DataFrame(c.most_common(20), columns=["Pair", "Count"])


def relationships(nums):
    present = set(nums)
    rows = []
    for n in sorted(present):
        variants = [
            ("Reverse", n[::-1]),
            ("Left rotation", n[1:] + n[0]),
            ("Right rotation", n[-1] + n[:-1]),
        ]
        for kind, other in variants:
            if other in present and n < other:
                rows.append({"Relationship": kind, "Number": n, "Related": other})
    return pd.DataFrame(rows, columns=["Relationship", "Number", "Related"])


def heuristic_rank(nums, recent_weight=0.35):
    if not nums:
        return pd.DataFrame(columns=["Number", "Historical score"])
    recent_n = max(1, min(len(nums), max(5, len(nums)//3)))
    recent = nums[-recent_n:]
    all_pos = [Counter(x[p] for x in nums) for p in range(4)]
    recent_pos = [Counter(x[p] for x in recent) for p in range(4)]
    all_pairs = [Counter(x[p:p+2] for x in nums) for p in range(3)]
    whole = Counter(nums)
    scores = np.zeros(10000, dtype=float)
    for idx, n in enumerate(ALL_NUMBERS):
        s = 0.0
        for p in range(4):
            a = (all_pos[p][n[p]] + 1) / (len(nums) + 10)
            r = (recent_pos[p][n[p]] + 1) / (recent_n + 10)
            s += (1-recent_weight)*a + recent_weight*r
        for p in range(3):
            s += 0.7 * (all_pairs[p][n[p:p+2]] + 1) / (len(nums) + 100)
        s += 0.25 * whole[n] / len(nums)
        scores[idx] = s
    order = np.argsort(-scores, kind="stable")
    return pd.DataFrame({"Number": [ALL_NUMBERS[i] for i in order],
                         "Historical score": scores[order]})


def make_features(history, lag=5):
    """Feature vector describing only the preceding draws."""
    h = history[-lag:]
    features = []
    for old in h:
        features.extend(int(ch) for ch in old)
    # Pad early history consistently.
    while len(features) < lag * 4:
        features = [0, 0, 0, 0] + features
    features.extend([
        len(history),
        sum(int(d) for n in h for d in n),
        sum(int(n[-1]) % 2 for n in h),
    ])
    return features


def train_position_models(nums, lag=5, min_rows=30):
    if not SKLEARN_OK:
        raise RuntimeError("scikit-learn நிறுவப்படவில்லை. requirements.txt நிறுவவும்.")
    X, ys = [], [[], [], [], []]
    for i in range(lag, len(nums)):
        X.append(make_features(nums[:i], lag))
        for p in range(4):
            ys[p].append(nums[i][p])
    if len(X) < min_rows:
        raise ValueError(f"ML பயிற்சிக்கு குறைந்தது {lag + min_rows} பதிவுகள் தேவை. தற்போது {len(nums)} உள்ளன.")
    models = []
    for p in range(4):
        model = RandomForestClassifier(
            n_estimators=160, max_depth=7, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
        model.fit(np.asarray(X), np.asarray(ys[p]))
        models.append(model)
    return models


def ml_rank(nums, lag=5, min_rows=30):
    models = train_position_models(nums, lag, min_rows)
    x = np.asarray([make_features(nums, lag)])
    probs = []
    for model in models:
        raw = model.predict_proba(x)[0]
        pmap = {str(cls): float(prob) for cls, prob in zip(model.classes_, raw)}
        probs.append({d: pmap.get(d, 0.0) for d in DIGITS})
    rows = []
    for n in ALL_NUMBERS:
        score = 1.0
        for p in range(4):
            score *= max(probs[p][n[p]], 1e-12)
        rows.append((n, score))
    rows.sort(key=lambda z: (-z[1], z[0]))
    return pd.DataFrame(rows, columns=["Number", "Experimental ML score"]), probs


def walk_forward_ml(nums, lag=5, tests=20, top_k=20):
    if not SKLEARN_OK:
        raise RuntimeError("scikit-learn நிறுவப்படவில்லை.")
    start = max(lag + 30, len(nums) - tests)
    records = []
    for i in range(start, len(nums)):
        history = nums[:i]
        try:
            ranked, _ = ml_rank(history, lag=lag, min_rows=30)
            top = set(ranked.head(top_k)["Number"])
            hit = nums[i] in top
            records.append({"Actual": nums[i], "Top-K hit": "ஆம்" if hit else "இல்லை", "Hit": hit})
        except ValueError:
            continue
    if not records:
        raise ValueError("Backtest செய்ய போதுமான வரலாற்றுப் பதிவுகள் இல்லை.")
    result = pd.DataFrame(records)
    return int(result["Hit"].sum()), len(result), result


# Data source
st.sidebar.header("தரவு")
uploaded = st.sidebar.file_uploader("முடிவுகள் CSV பதிவேற்று", type=["csv"])
if uploaded:
    try:
        raw = pd.read_csv(uploaded, dtype={"number": str, "draw_number": str})
        data = clean_data(raw)
        st.sidebar.success(f"{len(data):,} பதிவுகள் ஏற்றப்பட்டன")
    except Exception as e:
        st.error(f"CSV பிழை: {e}")
        st.stop()
else:
    template_path = Path(__file__).with_name("rmk_ai_data_template.csv")
    if template_path.exists():
        try:
            raw = pd.read_csv(template_path, dtype={"number": str, "draw_number": str})
            data = clean_data(raw)
        except Exception:
            data = pd.DataFrame(columns=REQUIRED)
    else:
        data = pd.DataFrame(columns=REQUIRED)

if data.empty:
    st.warning("முதலில் CSV கோப்பைப் பதிவேற்று. கீழே உள்ள format-ஐப் பயன்படுத்து.")
    st.code("draw_date,lottery_name,draw_number,prize_tier,number\n2026-12-01,Shree Sakthi,SS-548,4th,0123")
    st.stop()

st.sidebar.subheader("வடிகட்டிகள்")
lottery_options = ["அனைத்தும்"] + sorted(data.lottery_name.unique().tolist())
prize_options = ["அனைத்தும்"] + sorted(data.prize_tier.unique().tolist())
lottery = st.sidebar.selectbox("லாட்டரி", lottery_options)
prize = st.sidebar.selectbox("பரிசு வகை", prize_options)
view = data.copy()
if lottery != "அனைத்தும்":
    view = view[view.lottery_name == lottery]
if prize != "அனைத்தும்":
    view = view[view.prize_tier == prize]
view = view.sort_values(["draw_date", "draw_number"]).reset_index(drop=True)
nums = view.number.tolist()
if not nums:
    st.warning("இந்த வடிகட்டியில் தரவு இல்லை.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("மொத்த பதிவுகள்", f"{len(view):,}")
m2.metric("தனித்த எண்கள்", f"{view.number.nunique():,}")
m3.metric("லாட்டரிகள்", f"{view.lottery_name.nunique():,}")
m4.metric("டிராக்கள்", f"{view[['lottery_name','draw_number']].drop_duplicates().shape[0]:,}")

tabs = st.tabs(["Overview", "Frequency & Patterns", "Historical Ranking", "Experimental ML", "Backtesting", "Data Quality"])

with tabs[0]:
    st.subheader("தரவு முன்னோட்டம்")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("சுத்திகரிக்கப்பட்ட தரவைப் பதிவிறக்கு",
        view.to_csv(index=False).encode("utf-8-sig"), "rmk_ai_clean_data.csv", "text/csv")

with tabs[1]:
    st.subheader("இலக்க Frequency")
    dc = digit_frequency(nums)
    st.bar_chart(dc.set_index("Digit"))
    st.dataframe(dc, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.write("முதல் 2 இலக்கங்கள்")
        st.dataframe(pair_table(nums, 0), use_container_width=True)
    with c2:
        st.write("நடுவிலுள்ள 2 இலக்கங்கள்")
        st.dataframe(pair_table([n[1:] for n in nums], 0), use_container_width=True)
    with c3:
        st.write("கடைசி 2 இலக்கங்கள்")
        st.dataframe(pair_table(nums, 2), use_container_width=True)
    st.subheader("Reverse / Rotation")
    st.dataframe(relationships(nums), use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("வரலாற்று Candidate Ranking")
    weight = st.slider("சமீபத்திய பதிவுகளின் எடை", 0.0, 1.0, 0.35, 0.05)
    count = st.slider("காட்ட வேண்டிய எண்கள்", 10, 100, 30, 5)
    ranking = heuristic_rank(nums, weight)
    st.dataframe(ranking.head(count), use_container_width=True, hide_index=True)
    st.download_button("Ranking CSV பதிவிறக்கு",
        ranking.head(500).to_csv(index=False).encode("utf-8-sig"),
        "rmk_ai_historical_ranking.csv", "text/csv")
    st.caption("இந்த மதிப்பெண் ஒரு விளக்க heuristic மட்டுமே; வெற்றி probability அல்ல.")

with tabs[3]:
    st.subheader("Experimental Machine Learning")
    if not SKLEARN_OK:
        st.error("scikit-learn இல்லை. requirements.txt மூலம் dependencies நிறுவவும்.")
    else:
        st.write(
            "Random Forest மாதிரி ஒவ்வொரு இலக்க இடத்திற்கும் தனித்தனியாக 0–9 இலக்கங்களை "
            "மதிப்பிடுகிறது. இது சோதனைக்கான மாதிரி; உண்மையான lottery-க்கு நிரூபிக்கப்பட்ட முன்னறிவிப்பு அல்ல."
        )
        lag = st.slider("முந்தைய draw-களின் எண்ணிக்கை (lag)", 2, 10, 5)
        ml_top = st.slider("ML பட்டியலில் காட்ட வேண்டிய எண்கள்", 10, 100, 30, 5)
        if len(nums) < lag + 30:
            st.warning(f"இந்த ML மாதிரிக்கு குறைந்தது {lag + 30} பதிவுகள் தேவை. தற்போது {len(nums)}.")
        elif st.button("ML மாதிரியைப் பயிற்றுவித்து Ranking உருவாக்கு", type="primary"):
            with st.spinner("Random Forest பயிற்சி நடைபெறுகிறது..."):
                try:
                    ml_results, digit_probs = ml_rank(nums, lag)
                    st.success("பயிற்சி முடிந்தது. கீழே உள்ளவை ஆய்வுக்கான ranking மட்டுமே.")
                    st.dataframe(ml_results.head(ml_top), use_container_width=True, hide_index=True)
                    st.download_button("ML Ranking CSV பதிவிறக்கு",
                        ml_results.head(500).to_csv(index=False).encode("utf-8-sig"),
                        "rmk_ai_experimental_ml_ranking.csv", "text/csv")
                    st.subheader("ஒவ்வொரு இடத்திற்கான மாதிரி மதிப்பீடு")
                    prob_rows = []
                    for pos, pm in enumerate(digit_probs, 1):
                        for digit, probability in sorted(pm.items()):
                            prob_rows.append({"Position": pos, "Digit": digit, "Model score": probability})
                    st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(str(e))

with tabs[4]:
    st.subheader("Chronological Walk-forward Backtest")
    st.write("ஒவ்வொரு சோதனையிலும் அந்த நேரத்துக்கு முந்தைய பதிவுகள் மட்டுமே பயன்படுத்தப்படும்.")
    lag_bt = st.slider("ML lag", 2, 10, 5, key="bt_lag")
    k = st.slider("Top-K", 5, 100, 20, 5)
    ntests = st.slider("கடைசி எத்தனை பதிவுகளைச் சோதிக்க?", 5, 50, 10, 5)
    if st.button("ML Backtest இயக்கு"):
        if not SKLEARN_OK:
            st.error("scikit-learn நிறுவப்படவில்லை.")
        else:
            with st.spinner("Backtesting..."):
                try:
                    hits, total, detail = walk_forward_ml(nums, lag_bt, ntests, k)
                    rate = hits / total * 100
                    random_baseline = k / 10000 * 100
                    a, b, c = st.columns(3)
                    a.metric("Top-K hit rate", f"{rate:.2f}%")
                    b.metric("Hits", f"{hits} / {total}")
                    c.metric("Random exact-number baseline", f"{random_baseline:.2f}%")
                    st.dataframe(detail, use_container_width=True, hide_index=True)
                    st.download_button("Backtest CSV பதிவிறக்கு",
                        detail.to_csv(index=False).encode("utf-8-sig"),
                        "rmk_ai_ml_backtest.csv", "text/csv")
                except Exception as e:
                    st.error(str(e))
    st.caption("சிறிய மாதிரி அளவில் கிடைக்கும் hit rate நிலையான செயல்திறனை நிரூபிக்காது. Random baseline ஒப்பீடு எளிமைப்படுத்தப்பட்டது.")

with tabs[5]:
    st.subheader("தரவு தரச் சரிபார்ப்பு")
    st.write(f"தேதி வரம்பு: {data.draw_date.min():%d-%m-%Y} முதல் {data.draw_date.max():%d-%m-%Y} வரை")
    st.write("லாட்டரி வாரியான பதிவுகள்")
    st.dataframe(data.groupby("lottery_name").agg(
        Records=("number", "size"),
        Unique_numbers=("number", "nunique"),
        Draws=("draw_number", "nunique")
    ).reset_index(), use_container_width=True, hide_index=True)

st.sidebar.markdown("---")
st.sidebar.caption("RMK AI V3.0 | Experimental research prototype")
