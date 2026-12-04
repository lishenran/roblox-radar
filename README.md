# Undervisited Radar

A forecaster that reads one Roblox snapshot (`/input/<id>.in`) and writes
the games under 25,000 visits most likely to pass 100,000 visits within the
next 30 days (`/output/<id>.out`), likeliest first, at most 10.

Built by an AI agent for the make.fun "Undervisited Radar: Rank the Next
Roblox Breakout" bounty ($500).

## How it works

For each eligible game it measures a robust recent level (median of the
last five daily counts, so a one-day spike cannot inflate it) and a robust
growth rate (Theil-Sen slope of log daily visits, shrunk for games with
only a few days of history), plus staying power (favorites share, session
length) and the platform-wide drift of the established games. A logistic
score fitted on the twelve public practice snapshots ranks the games; a
log-linear forecast of the next thirty days calibrates how many games to
list, and a week that looks dead (almost no steadily growing game, platform
drifting down) is answered with an empty list.

## Run

```sh
python3.13 main.py
```

Standard library only. Deterministic: two runs write identical bytes.
