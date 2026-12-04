#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to pass 100,000 visits.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  The ranking is a small forecaster fitted on the twelve
public practice snapshots:

* a robust level for each game (median of its last five daily counts, so a
  one-day spike cannot inflate it),
* a robust growth rate (Theil-Sen slope of log daily visits, shrunk when a
  game has only a few days of history),
* staying power (favorites share, session length) and the platform-wide
  drift of the established games,
* a logistic score for ranking, plus a log-linear forecast of the next
  thirty days used to calibrate how many games to list and to spot a week
  where nothing will break out (then the answer is the empty list).

Standard library only.  Fully deterministic: no randomness, ties broken by
game id, so two runs write identical bytes.
"""

import json
import math
import os
import statistics

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
BREAKOUT_VISITS = 100000
ELIGIBLE_BELOW = 25000

# Logistic-regression weights for ranking, fitted on the twelve practice
# snapshots (features standardised with MU / SD below).
LOGIT_W = [0.9721, 0.1217, 0.4709, 0.2661, -0.7909, -0.2755,
           0.459, 0.5351, -0.4767, 0.592, 0.0719, -0.1684]
LOGIT_B = -3.9044
LOGIT_NAMES = ["ts", "ts7", "fav", "sess", "logage", "young",
               "drift", "loglvl", "needlvl", "loglpd", "yfav", "ylvl"]
MU = {"ts": 0.0072, "ts7": -0.0001, "fav": 0.0525, "sess": 13.8987,
      "logage": 3.5728, "young": 0.2563, "drift": 1.0857, "loglvl": 4.6539,
      "needlvl": 6.7931, "loglpd": 4.4867, "yfav": 0.0133, "ylvl": 1.4643}
SD = {"ts": 0.0684, "ts7": 0.1247, "fav": 0.0298, "sess": 7.7481,
      "logage": 1.5817, "young": 0.4366, "drift": 0.1607, "loglvl": 1.5583,
      "needlvl": 1.5885, "loglpd": 1.6581, "yfav": 0.0275, "ylvl": 2.5571}

# Log-linear forecast of log(next-30-days / (30 * level)), fitted on the
# same practice snapshots; used only to calibrate the probabilities that
# decide how long the list should be.
OLS_BETA = [0.7799, 6.1806, 0.6527, 2.9913, 0.0074,
            -0.1586, -0.1804, 0.562, -0.2289]
OLS_NAMES = ["ts", "ts7", "fav", "sess", "logage", "young", "drift", "loglvl"]
OLS_SD = 0.7575

# Rank weights 1 / log2(i + 1) for i = 1..10.
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def median(xs):
    return statistics.median(xs) if xs else 0.0


def theil_sen(daily):
    """Robust slope of log(daily + 1) over the days with visits."""
    pts = [(i, math.log(v + 1)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            slopes.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
    return statistics.median(slopes)


def platform_drift(games):
    """Second-half / first-half daily visits of the established games."""
    first = 0
    second = 0
    for g in games:
        daily = g.get("daily_visits") or []
        if g.get("visits", 0) >= ELIGIBLE_BELOW and daily:
            half = len(daily) // 2
            first += sum(daily[:half])
            second += sum(daily[half:])
    return second / first if first > 0 else 1.0


def game_features(game, drift):
    daily = game.get("daily_visits") or []
    nonzero = [v for v in daily if v > 0]
    if len(nonzero) >= 5:
        level = median(daily[-5:])
    elif nonzero:
        level = median(nonzero)
    else:
        level = 0.0
    shrink = min(len(nonzero), 7) / 7.0
    ts = theil_sen(daily) * shrink
    recent = [v for v in daily[-7:] if v > 0]
    ts7 = theil_sen(daily[-7:]) * min(len(recent), 7) / 7.0
    visits = game.get("visits", 0)
    age = max(game.get("days_since_release", 1), 1)
    young = 1.0 if age < 14 else 0.0
    fav = game.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min", 10.0)
    loglvl = math.log(level) if level > 0 else 0.0
    need = max(BREAKOUT_VISITS - visits, 1)
    lpd = visits / age
    return {
        "ts": ts,
        "ts7": ts7,
        "fav": fav,
        "sess": sess,
        "logage": math.log(age),
        "young": young,
        "drift": drift,
        "loglvl": loglvl,
        "needlvl": math.log(need / level) if level > 0 else math.log(need),
        "loglpd": math.log(lpd) if lpd > 0 else 0.0,
        "yfav": young * fav,
        "ylvl": young * loglvl,
        "level": level,
        "visits": visits,
    }


def sigmoid(x):
    if x > 30.0:
        return 1.0
    if x < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rank_score(feat):
    z = LOGIT_B
    for name, w in zip(LOGIT_NAMES, LOGIT_W):
        z += w * (feat[name] - MU[name]) / SD[name]
    return sigmoid(z)


def breakout_prob(feat):
    """Calibrated P(breakout) from the log-linear 30-day forecast."""
    z = OLS_BETA[0]
    for name, w in zip(OLS_NAMES, OLS_BETA[1:]):
        z += w * feat[name]
    forecast = feat["visits"] + 30.0 * feat["level"] * math.exp(z)
    if forecast <= 0:
        return 0.0
    return norm_cdf(math.log(forecast / BREAKOUT_VISITS) / OLS_SD)


def week_is_dead(games, feats):
    """True when the week looks like one where nothing breaks out.

    Only trusted on full snapshots (enough eligible games): a dead week
    has almost no steadily growing game and a platform drifting down.
    """
    if len(feats) < 100:
        return False
    growing = sum(1 for f in feats if f["ts"] > 0.1)
    drift = feats[0]["drift"] if feats else 1.0
    med_ts = statistics.median([f["ts"] for f in feats])
    if growing <= 5 and drift < 1.0:
        return True
    return growing <= 10 and drift < 0.97 and med_ts < -0.012


def climate_breakouts(feats):
    growing = sum(1 for f in feats if f["ts"] > 0.1)
    if growing >= 35:
        return 12.0
    if growing >= 20:
        return 6.0
    if growing >= 8:
        return 3.5
    return 2.5


def choose_length(probs, expected_breakouts):
    """List length maximising the expected score.

    probs are the calibrated breakout probabilities in ranked order.
    A longer list helps while the number of picks stays below the number
    of breakouts; beyond that each extra pick dilutes the score unless
    its probability beats the score so far.  Length 0 scores 1 only when
    nothing breaks out, which happens with probability exp(-expected).
    """
    best_k = 0
    best_ev = math.exp(-expected_breakouts)
    for k in range(1, min(10, len(probs)) + 1):
        denom = sum(RANK_W[:int(math.ceil(max(k, expected_breakouts)))])
        if denom <= 0:
            continue
        numer = sum(probs[i] * RANK_W[i] for i in range(k))
        ev = numer / denom
        if ev > best_ev:
            best_ev = ev
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    feats = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_BELOW:
            continue
        feat = game_features(game, drift)
        feats.append(feat)
        scored.append((rank_score(feat), breakout_prob(feat), game["id"]))
    if not scored:
        return []
    if week_is_dead(games, feats):
        return []
    scored.sort(key=lambda item: (-item[0], item[2]))
    probs = [item[1] for item in scored]
    expected = max(sum(probs), climate_breakouts(feats))
    k = choose_length(probs, expected)
    return [item[2] for item in scored[:k]]


def main():
    in_name = None
    try:
        names = sorted(os.listdir(INPUT_DIR))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None and names:
        in_name = names[0]
    ranked = []
    if in_name is not None:
        with open(os.path.join(INPUT_DIR, in_name), "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
    out_id = in_name[:-3] if in_name and in_name.endswith(".in") else "answer"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, out_id + ".out"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
