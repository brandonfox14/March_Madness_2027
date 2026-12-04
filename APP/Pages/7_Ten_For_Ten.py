"""March Metrics | 7_Ten_For_Ten.py

Ten-for-Ten: conservative modeled alternate lines, historical grading, and
pregame snapshot archive. Save in APP/Pages/. Uses existing V3 helpers.

IMPORTANT: Projections are estimates, NOT guarantees or book-quoted prices.
Alternate lines are hypothetical until a sportsbook offers and prices them.
"""
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _v3_shared as v
from _march_workflow import load_data, prep_for_day

TRACK_PATH = v.DATA / "TEN4TEN-Table 1.csv"
CORRECT_FILES = ["Correct_Rate-Table 1.csv", "Correct_Rate.csv", "Correct_Rate-THE_TABLE.csv"]
TARGET = 0.99
MAX_ADJUST = 15.0
MAX_PICKS = 10
# Guardrails for model uncertainty in the absence of independent backtests.
MIN_MARGIN_SD = 16.0
MIN_TOTAL_SD = 22.0
TRACK_COLUMNS = [
    "GameID", "Date", "Team1", "Team1Acronym", "Team2", "Team2Acronym",
    "Pick", "PickType", "SideAcronym", "Line", "MarketReference", "Adjustment",
    "ModelProbability", "ModelProbability90", "ModelProbability95",
    "Line95", "Line90", "ProjectedPTS1", "ProjectedPTS2", "MarginSD",
    "TotalSD", "ValidationGames", "ModelVersion", "SnapshotDate",
]


def numeric(value):
    return pd.to_numeric(value, errors="coerce")


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def code(value):
    return clean(value).upper()


def half_up(x):
    return math.ceil(float(x) * 2.0 - 1e-9) / 2.0


def half_down(x):
    return math.floor(float(x) * 2.0 + 1e-9) / 2.0


def line_text(x):
    x = float(x)
    return f"{x:+.1f}" if x != 0 else "+0.0"


def safe_file(path):
    if not path.is_file():
        return pd.DataFrame()
    f = v.read_csv(path)
    return f if f is not None else pd.DataFrame()


def game_rows(sources, day):
    schedule = sources.get("schedule")
    if schedule is None or schedule.empty:
        return pd.DataFrame()
    days = v.find_date(schedule)
    games = schedule.loc[days.eq(day)].copy()
    if "GameID" in games:
        games = games.drop_duplicates("GameID")
    return games


def completed_game_map(season, day):
    """Resolve two-sided COMP_STAT records without double-counting games."""
    if season is None or season.empty:
        return {}
    required = {"GAME_ID", "TEAM_ACR", "PTS", "OPP_PTS"}
    if not required.issubset(season.columns):
        return {}
    log = season.copy()
    log["_date"] = v.find_date(log)
    log = log.loc[log["_date"].notna() & log["_date"].lt(day)].copy()
    log["GAME_ID"] = log["GAME_ID"].map(code)
    log["TEAM_ACR"] = log["TEAM_ACR"].map(code)
    log["PTS"] = numeric(log["PTS"])
    log["OPP_PTS"] = numeric(log["OPP_PTS"])
    log = log.loc[log["GAME_ID"].ne("") & log["PTS"].notna() & log["OPP_PTS"].notna()]
    result = {}
    for (gid, acr), part in log.groupby(["GAME_ID", "TEAM_ACR"], sort=False):
        row = part.iloc[0]
        result[(gid, acr)] = (float(row["PTS"]), float(row["OPP_PTS"]))
    return result


def completed_scores(row, actual):
    gid = code(row.get("GameID", row.get("GAME_ID", "")))
    a, b = code(row.get("Team1Acronym", "")), code(row.get("Team2Acronym", ""))
    if (gid, a) in actual:
        return actual[(gid, a)]
    if (gid, b) in actual:
        p2, p1 = actual[(gid, b)]
        return p1, p2
    return None


def archive_calibration(day, actual):
    """Independent saved pregame forecasts allow honest residual measurement.
    No grades from today's games, no in-sample training fit counted as proof.
    """
    path = next((v.DATA / name for name in CORRECT_FILES if (v.DATA / name).is_file()), None)
    saved = safe_file(path) if path is not None else pd.DataFrame()
    source = "Correct_Rate"
    if saved.empty:
        saved = safe_file(TRACK_PATH)
        source = "TEN4TEN (selected games only; selection bias possible)"
    if saved.empty:
        return {"n": 0, "margin_sd": MIN_MARGIN_SD, "total_sd": MIN_TOTAL_SD,
                "margin_bias": 0.0, "total_bias": 0.0, "source": "none"}
    errors = []
    for _, r in saved.iterrows():
        d = pd.to_datetime(r.get("Date", ""), errors="coerce")
        if pd.isna(d) or d >= day:
            continue
        forecast1 = numeric(r.get("Projected_PTS1", r.get("ProjectedPTS1", np.nan)))
        forecast2 = numeric(r.get("Projected_PTS2", r.get("ProjectedPTS2", np.nan)))
        pair = completed_scores(r, actual)
        if pair is None or not (np.isfinite(forecast1) and np.isfinite(forecast2)):
            continue
        p1, p2 = pair
        errors.append([(p1-p2)-(float(forecast1)-float(forecast2)),
                       (p1+p2)-(float(forecast1)+float(forecast2))])
    if len(errors) < 30:
        return {"n": len(errors), "margin_sd": MIN_MARGIN_SD, "total_sd": MIN_TOTAL_SD,
                "margin_bias": 0.0, "total_bias": 0.0, "source": source}
    err = np.asarray(errors)
    # High-percentile error spread and a modest variance inflation for reliability.
    sd_margin = max(MIN_MARGIN_SD, float(np.std(err[:, 0], ddof=1)) * 1.15)
    sd_total = max(MIN_TOTAL_SD, float(np.std(err[:, 1], ddof=1)) * 1.15)
    strength = min(0.7, len(err) / (len(err) + 100))
    return {"n": len(err), "margin_sd": sd_margin, "total_sd": sd_total,
            "margin_bias": float(np.clip(np.mean(err[:, 0]) * strength, -4, 4)),
            "total_bias": float(np.clip(np.mean(err[:, 1]) * strength, -5, 5)),
            "source": source}


def spread_reference(fixture, ctx1, ctx2, a, b):
    """Return market spread from each team's perspective, or NaN if not resolvable."""
    raw = numeric(fixture.get("Spread", np.nan))
    if not np.isfinite(raw):
        return np.nan, np.nan
    fav = v.key_text(fixture.get("Favorite", ""))
    names_a = {ctx1["TEAM"], v.key_text(ctx1.get("NAME", "")), a.casefold()}
    names_b = {ctx2["TEAM"], v.key_text(ctx2.get("NAME", "")), b.casefold()}
    if fav in names_a and fav not in names_b:
        return -abs(float(raw)), abs(float(raw))
    if fav in names_b and fav not in names_a:
        return abs(float(raw)), -abs(float(raw))
    # Do NOT guess which team's spread is signed when Favorite is unknown.
    return np.nan, np.nan


def probability(kind, direction, line, mean_margin, sd_margin, mean_total, sd_total):
    """Continuous normal tail models; a half-point line avoids pushes."""
    if kind == "ML":
        return float(norm.cdf(direction * mean_margin / sd_margin))
    if kind == "SPREAD":
        return float(norm.cdf((direction * mean_margin + line) / sd_margin))
    if kind == "TOTAL":
        z = (mean_total - line) / sd_total
        return float(norm.cdf(z if direction == 1 else -z))
    return np.nan


def alt_lines(kind, direction, reference):
    """Signed side spreads or totals within exactly +/-15 of market reference."""
    if kind == "ML":
        return [np.nan]
    if not np.isfinite(reference):
        return []
    lo, hi = half_up(reference-MAX_ADJUST), half_down(reference+MAX_ADJUST)
    return [round(float(x), 2) for x in np.arange(lo, hi+0.01, 0.5)
            if abs(float(x)-reference) <= MAX_ADJUST+1e-9]


def aggressive_line(kind, direction, reference, threshold, mm, sm, mt, st):
    """The most competitive available alternate line at >= threshold.
    ML has no adjustable line, so return only if the win meets the target.
    """
    candidates = [(x, probability(kind, direction, x, mm, sm, mt, st))
                  for x in alt_lines(kind, direction, reference)]
    good = [x for x, p in candidates if p >= threshold-1e-12]
    if not good:
        return None
    if kind == "ML":
        return "ML"
    # For spreads, lower signed points = more aggressive; for totals OVER higher,
    # UNDER lower. This keeps reference lines commercially less extreme.
    if kind == "SPREAD":
        return min(good)
    return max(good) if direction == 1 else min(good)


def make_candidate(kind, direction, reference, fixture, acr, team, mm, sm, mt, st):
    line = aggressive_line(kind, direction, reference, TARGET, mm, sm, mt, st)
    if line is None:
        return None
    p = probability(kind, direction, np.nan if kind == "ML" else line, mm, sm, mt, st)
    line95 = aggressive_line(kind, direction, reference, 0.95, mm, sm, mt, st)
    line90 = aggressive_line(kind, direction, reference, 0.90, mm, sm, mt, st)
    if kind == "ML":
        pick = f"{team} ML"
    elif kind == "SPREAD":
        pick = f"{team} {line_text(line)}"
    else:
        pick = f"{'Over' if direction == 1 else 'Under'} {line:.1f}"
    return {"Pick": pick, "PickType": "MONEYLINE" if kind == "ML" else
            ("SPREAD" if kind == "SPREAD" else ("OVER" if direction == 1 else "UNDER")),
            "SideAcronym": acr if kind != "TOTAL" else "",
            "Line": line, "MarketReference": reference,
            "Adjustment": abs(line-reference) if kind != "ML" else 0.0,
            "ModelProbability": p,
            "ModelProbability90": probability(kind, direction, np.nan if kind == "ML" else line90,
                                              mm, sm, mt, st) if line90 is not None else np.nan,
            "ModelProbability95": probability(kind, direction, np.nan if kind == "ML" else line95,
                                              mm, sm, mt, st) if line95 is not None else np.nan,
            "Line90": (line90 if kind == "ML" else line_text(line90) if kind == "SPREAD" else
                       f"{'Over' if direction == 1 else 'Under'} {line90:.1f}") if line90 is not None else "Not within ±15",
            "Line95": (line95 if kind == "ML" else line_text(line95) if kind == "SPREAD" else
                       f"{'Over' if direction == 1 else 'Under'} {line95:.1f}") if line95 is not None else "Not within ±15"}


def build_candidates(sources, day, confidence, only_90=False):
    """Use precisely the V3 date-filtered training and matchup score blend."""
    todays = game_rows(sources, day)
    if todays.empty:
        return pd.DataFrame(), 0, []
    catalog, games, current, engine = prep_for_day(sources, day)
    if games.empty:
        return pd.DataFrame(), len(todays), ["No completed prior games to build a forecast."]
    cache, items, failures = {}, [], []
    for _, f in todays.iterrows():
        a, b = code(f.get("Team1Acronym", "")), code(f.get("Team2Acronym", ""))
        gid = code(f.get("GameID", ""))
        if not gid:
            gid = f"{a}-{b}-{day:%m-%d-%Y}"
        if a not in catalog.index or b not in catalog.index or a == b:
            failures.append(f"{gid}: unknown/mismatched team acronyms")
            continue
        try:
            ctx1 = v.make_context(a, b, f.get("Home_Team", ""), f.get("Location", ""), catalog)
            ctx2 = v.make_context(b, a, f.get("Home_Team", ""), f.get("Location", ""), catalog)
            def side(ctx):
                k = (ctx["TEAM"], ctx["Coach"], ctx["OPP_CONF"], ctx["HAN"])
                if k not in cache:
                    cache[k] = v.forecast_side(games, ctx)
                return cache[k]
            first, second = side(ctx1), side(ctx2)
            if first is None or second is None:
                continue
            historical = v.model_matchup(first, second)
            historic = np.array([historical["p1"], historical["p2"]], float)
            modeled = None
            if engine is not None:
                try:
                    modeled = v.v3_predict_regressions(engine, catalog, a, b, ctx1, ctx2, f)
                except (ValueError, KeyError, TypeError) as e:
                    failures.append(f"{gid}: regression unavailable ({e})")
            odds, _ = v.v3_odds_estimate(current, f, ctx1, ctx2)
            tendency = v.v3_tendency_adjustment(games, ctx1, ctx2, f)
            scores, _ = v.v3_blend_forecasts(historic, modeled, odds, tendency)
            if not np.isfinite(scores).all():
                continue
            sim = v.v3_simulate(scores[0], scores[1], first, second, engine, games, gid)
            sample_margin = sim[:, 0] - sim[:, 1]
            sample_total = sim[:, 0] + sim[:, 1]
            sm = max(float(np.std(sample_margin, ddof=1)), confidence["margin_sd"], MIN_MARGIN_SD)
            stot = max(float(np.std(sample_total, ddof=1)), confidence["total_sd"], MIN_TOTAL_SD)
            mm = float(scores[0] - scores[1] + confidence["margin_bias"])
            mt = float(scores[0] + scores[1] + confidence["total_bias"])
            spread_a, spread_b = spread_reference(f, ctx1, ctx2, a, b)
            total_line = numeric(f.get("OverUnder", np.nan))
            combos = [("ML", 1, np.nan, a, clean(f.get("Team1", a))),
                      ("ML", -1, np.nan, b, clean(f.get("Team2", b))),
                      ("SPREAD", 1, spread_a, a, clean(f.get("Team1", a))),
                      ("SPREAD", -1, spread_b, b, clean(f.get("Team2", b)))]
            if np.isfinite(total_line):
                combos += [("TOTAL", 1, float(total_line), "", ""),
                           ("TOTAL", -1, float(total_line), "", "")]
            for kind, direction, ref, acr, team in combos:
                candidate = make_candidate(kind, direction, ref, f, acr, team, mm, sm, mt, stot)
                if candidate is None:
                    continue
                if kind == "SPREAD":
                    for reference_key in ("Line90", "Line95"):
                        if candidate[reference_key] != "Not within ±15":
                            candidate[reference_key] = f"{team} {candidate[reference_key]}"
                candidate.update({
                    "GameID": gid, "Date": day.strftime("%m/%d/%Y"),
                    "Team1": clean(f.get("Team1", "")), "Team1Acronym": a,
                    "Team2": clean(f.get("Team2", "")), "Team2Acronym": b,
                    "ProjectedPTS1": round(float(scores[0]), 2),
                    "ProjectedPTS2": round(float(scores[1]), 2),
                    "MarginSD": round(sm, 2), "TotalSD": round(stot, 2),
                    "ValidationGames": int(confidence["n"]),
                    "ModelVersion": "V3/Ten4Ten conservative normal v1",
                    "SnapshotDate": day.strftime("%m/%d/%Y"),
                })
                items.append(candidate)
        except (ValueError, KeyError, TypeError, IndexError, FloatingPointError) as exc:
            failures.append(f"{gid}: {exc}")
    return pd.DataFrame(items), len(todays), failures


def select_picks(candidates):
    if candidates.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    c = candidates.copy()
    # Slightly favor less-adjusted lines on similarly high probabilities.
    c["selection_score"] = c["ModelProbability"] - 0.0003*c["Adjustment"]
    c = c.sort_values(["selection_score", "ModelProbability", "Adjustment"],
                      ascending=[False, False, True], kind="stable")
    c = c.drop_duplicates("GameID", keep="first").head(MAX_PICKS).copy()
    c = c.drop(columns=["selection_score"])
    for name in TRACK_COLUMNS:
        if name not in c:
            c[name] = np.nan
    return c[TRACK_COLUMNS].reset_index(drop=True)


def existing_archive(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    a = df.copy()
    a.columns = a.columns.astype(str).str.strip()
    for c in TRACK_COLUMNS:
        if c not in a:
            a[c] = np.nan
    a["GameID"] = a["GameID"].map(code)
    return a.loc[a["GameID"].ne(""), TRACK_COLUMNS].drop_duplicates("GameID", keep="first")


def merge_archive(old, new):
    """Never overwrite prior predictions with regenerated post-game forecasts."""
    return pd.concat([existing_archive(old), existing_archive(new)], ignore_index=True).drop_duplicates(
        "GameID", keep="first").reset_index(drop=True)


def grade_archive(archive, actual):
    result = existing_archive(archive)
    for c in ["ActualPTS1", "ActualPTS2", "Hit", "Result"]:
        result[c] = np.nan if c != "Result" else "Pending"
    for i, row in result.iterrows():
        pair = completed_scores(row, actual)
        if pair is None:
            continue
        p1, p2 = pair
        kind = clean(row.get("PickType", "")).upper()
        side = code(row.get("SideAcronym", ""))
        line = numeric(row.get("Line", np.nan))
        value = None
        if kind == "MONEYLINE":
            if side == code(row.get("Team1Acronym", "")):
                value = p1-p2
            elif side == code(row.get("Team2Acronym", "")):
                value = p2-p1
        elif kind == "SPREAD" and np.isfinite(line):
            if side == code(row.get("Team1Acronym", "")):
                value = p1-p2+float(line)
            elif side == code(row.get("Team2Acronym", "")):
                value = p2-p1+float(line)
        elif kind == "OVER" and np.isfinite(line):
            value = p1+p2-float(line)
        elif kind == "UNDER" and np.isfinite(line):
            value = float(line)-p1-p2
        if value is None:
            continue
        result.at[i, "ActualPTS1"] = p1
        result.at[i, "ActualPTS2"] = p2
        result.at[i, "Hit"] = 1.0 if value > 0 else 0.0 if value < 0 else np.nan
        result.at[i, "Result"] = "Win" if value > 0 else "Loss" if value < 0 else "Push"
    return result


def wilson_lower(wins, total, z=1.96):
    if total <= 0:
        return 0.0
    p = wins/total
    den = 1 + z*z/total
    return float((p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total + z*z/(4*total*total)))/den)


# ----------------------- STREAMLIT INTERFACE -------------------------------
st.title("March Metrics — Ten For Ten")
st.caption("Conservative alternate-line candidates · up to 10 different games · saved results in TEN4TEN")
st.warning("No sports bet is guaranteed. The displayed percentages are MODEL estimates, not "
           "verified 99% success probabilities. Alternate lines and their prices must be "
           "checked at a sportsbook. Never treat a simulated 99% as a promise.")

try:
    sources = load_data()
    dates = sources.get("date")
    if dates is None or dates.empty:
        st.error("Missing Current_Day-Table 1.csv")
        st.stop()
    day = v.date_from_row(dates.iloc[0])
except (KeyError, ValueError, TypeError) as exc:
    st.error(f"Unable to determine the databook date: {exc}")
    st.stop()

actual = completed_game_map(sources.get("season"), day)
calibration = archive_calibration(day, actual)
old = existing_archive(safe_file(TRACK_PATH))
with st.expander("Methodology and the 30-expert evaluation framework", expanded=False):
    st.markdown("""
    **Three lenses, ten criteria each (a structured checklist, not 30 real people):**

    **Sports-betting lens:** price availability, vig, market baseline, maximum 15-point
    adjustment, alternate-line liquidity, parlay correlation, effective sample size,
    push rules, closing-line changes, and avoiding picks forced to fill ten slots.

    **Statistical lens:** pregame-only data, chronological validation, opponent adjustments,
    coaching history, model uncertainty, residual errors, sample-size uncertainty,
    probability calibration, multiple-comparison selection, and confidence intervals.

    **Basketball lens:** home advantage, opponent ability, efficiency, pace, rebounding,
    turnovers, shooting mix, core players, coaching, overtime/tail outcomes, and schedule context.

    Every game uses the **same V3 blended score forecast** as Today's Games. A conservative
    normal tail model is fitted over the forecast with an uncertainty floor of **16 points
    for margins** and **22 points for totals**; out-of-sample saved forecast errors can
    increase those floors but cannot decrease them. Exact 99% confidence is not verified
    merely because a model outputs 0.99. Only one line per game can be selected.

    **Allowed markets:** outright ML (no alternate line); alternate team spreads within
    ±15 points of the listed market spread; alternate totals within ±15 points of the
    listed game total. The 95% and 90% references are the *tightest permitted lines*
    meeting the respective modeled threshold. No odds are inferred or invented.
    """)

st.write(f"**Databook date:** {day:%B %d, %Y}")
c1, c2, c3 = st.columns(3)
c1.metric("Past saved score forecasts", f"{calibration['n']:,}")
st.caption(f"Historical uncertainty calibration source: {calibration['source']}")
c2.metric("Margin uncertainty floor", f"{calibration['margin_sd']:.1f} pts")
c3.metric("Total uncertainty floor", f"{calibration['total_sd']:.1f} pts")
if calibration["n"] < 30:
    st.info("Fewer than 30 finished, archived pregame score forecasts were found in Correct_Rate. "
            "Uncertainty is intentionally conservative, and 99% accuracy is unverified. "
            "As archived forecasts accumulate, historical errors can increase the model's uncertainty.")

st.subheader("Today's very-high-confidence candidates")
try:
    with st.spinner("Running V3 forecasts and evaluating alternate-line thresholds..."):
        candidates, n_games, failures = build_candidates(sources, day, calibration)
except Exception as exc:
    st.error(f"Could not produce candidates: {exc}")
    st.stop()

picks = select_picks(candidates)
st.caption(f"{n_games} scheduled games · {0 if candidates.empty else candidates.GameID.nunique()} "
           f"games with modeled ≥99% candidate lines · {len(picks)} selections "
           f"(maximum {MAX_PICKS}, no forced picks).")
if failures:
    with st.expander(f"{len(failures)} matchup data notes"):
        st.write("\n".join(failures[:40]))

if picks.empty:
    st.info("No candidate met the conservative model's 99% threshold within the permitted "
            "line-adjustment limits. No bets are recommended by this page today.")
else:
    display = picks[["Pick", "Team1", "Team2", "ModelProbability", "Line95", "Line90",
                     "MarketReference", "Adjustment"]].copy()
    display["ModelProbability"] = display["ModelProbability"].map(lambda x: f"{x:.2%}")
    display = display.rename(columns={"ModelProbability": "Estimated chance",
                                      "Line95": "95% modeled line", "Line90": "90% modeled line",
                                      "MarketReference": "Market line", "Adjustment": "Moved (pts)"})
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.caption("For spreads, 95%/90% reference values are signed handicaps for the same "
               "team. For totals, Over/Under is written explicitly. ML has no alternate line.")
    independent_joint = float(np.prod(picks["ModelProbability"].to_numpy(float)))
    st.metric("Naive modeled probability all legs win", f"{independent_joint:.2%}")
    st.caption("This product assumes independent legs and calibrated probabilities—neither "
               "is established. It is NOT a validated parlay probability. Selection also "
               "amplifies model-estimation error. No payout is estimated without real prices.")
    st.download_button("Download today's TEN4TEN picks", picks.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"TEN4TEN_{day:%Y-%m-%d}.csv", mime="text/csv")

st.divider()
st.subheader("Save projections before the games")
merged = merge_archive(old, picks)
st.download_button("Download UPDATED TEN4TEN-Table 1.csv (saved + today's)",
                   merged.to_csv(index=False).encode("utf-8-sig"),
                   file_name="TEN4TEN-Table 1.csv", mime="text/csv",
                   help="Preserves earlier game predictions; does not rewrite them.")
st.caption("Import this into your Numbers TEN4TEN table, then export the updated "
           "TEN4TEN-Table 1.csv to Data/27_March_Madness_Data/ for tomorrow. "
           "The Streamlit page cannot directly modify Numbers or your GitHub data files.")

st.divider()
st.subheader("Historical TEN4TEN accuracy and learning log")
if old.empty:
    st.info("No saved TEN4TEN archive found yet. Before game time, save the current picks "
            "to TEN4TEN-Table 1.csv. Tomorrow, completed games will be graded using COMP_STAT.")
else:
    graded = grade_archive(old, actual)
    finals = graded.loc[graded["Result"].isin(["Win", "Loss"])].copy()
    wins = int((finals["Result"] == "Win").sum())
    total = len(finals)
    hit_rate = wins/total if total else np.nan
    days = graded.groupby("Date", dropna=False)["Result"].agg(
        games="count", wins=lambda x: int((x == "Win").sum()),
        losses=lambda x: int((x == "Loss").sum()),
        pushes=lambda x: int((x == "Push").sum()))
    days["Record"] = days["wins"].astype(str)+"-"+days["losses"].astype(str)
    days["AllCorrect"] = (days["wins"] == days["games"]) & (days["games"] >= 10)
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Graded pick accuracy", f"{hit_rate:.1%}" if total else "N/A")
    f2.metric("Correct / graded", f"{wins} / {total}")
    f3.metric("10-for-10 days", str(int(days["AllCorrect"].sum())))
    lower = wilson_lower(wins, total)
    f4.metric("95% lower confidence", f"{lower:.1%}" if total else "N/A")
    st.caption("A ≥90% proven accuracy claim is displayed only when the lower 95% "
               "confidence bound of completed, non-push picks reaches 90%. "
               "Selected picks are not an unbiased sample of all markets.")
    if total and lower >= 0.90:
        st.success("Historical saved picks meet the ≥90% conservative accuracy threshold "
                   "over the observed sample. This still does not guarantee future results.")
    else:
        st.info("The saved results have NOT established a ≥90% conservative accuracy "
                "threshold yet. The page will keep reporting results without hiding misses.")
    st.dataframe(days.sort_index(ascending=False).reset_index(),
                 hide_index=True, use_container_width=True)
    detail = ["Date", "GameID", "Pick", "ModelProbability", "ProjectedPTS1",
              "ProjectedPTS2", "ActualPTS1", "ActualPTS2", "Result", "Hit"]
    st.dataframe(graded[detail], hide_index=True, use_container_width=True)
    st.download_button("Download graded TEN4TEN history", graded.to_csv(index=False).encode("utf-8-sig"),
                       file_name="TEN4TEN_Graded_History.csv", mime="text/csv")
    mistakes = graded.loc[graded["Result"] == "Loss"].copy()
    if not mistakes.empty:
        st.markdown("**Loss review — largest missed confidence first**")
        st.dataframe(mistakes.sort_values("ModelProbability", ascending=False)[detail],
                     hide_index=True, use_container_width=True)

st.caption("Designed for the app's available CSVs. Real sportsbook alternate lines, prices, "
           "and availability are NOT retrieved here. Never assume a 5× payout.")
