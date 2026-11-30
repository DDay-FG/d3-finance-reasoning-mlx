#!/usr/bin/env python3
"""Gap-weighted finance topic list for the booster run.

Concentrates new generation on the subfields that are THIN or MISSING in the current
434-example finance set, per the user's named priorities. Weights = relative sampling
frequency; gaps get more, already-strong areas get a light refresh for variety.

gen_dataset.py imports BOOST_TOPICS when --boost is passed.
"""

# (topic, weight) — higher weight = sampled more often
BOOST_TOPICS = [
    # ---- MISSING entirely (highest priority) ----
    ("Strategic finance: capital allocation frameworks, ROIC vs WACC value creation, buyback vs "
     "dividend vs reinvestment, capital structure optimization, scenario & sensitivity planning, "
     "long-range financial planning and driver-based models", 5),
    ("Alternative assets: private credit/direct lending, real assets & infrastructure, hedge fund "
     "strategies (long/short, event-driven, global macro), venture & growth equity, secondaries, "
     "fund-of-funds, J-curve, DPI/RVPI/TVPI, capital calls & distributions, illiquidity premia", 5),

    # ---- THIN (high priority) ----
    ("Structured finance & securitization (advanced): CLO mechanics & arbitrage, ABS/MBS/CMBS "
     "tranching, credit enhancement, cash-flow waterfalls, OC/IC coverage tests, excess spread, "
     "prepayment (CPR/PSA) & extension risk, WAL, subordination, rating agency stress, NAV triggers", 5),
    ("Financial engineering (advanced): replication & no-arbitrage pricing, put-call parity, "
     "risk-neutral valuation, term-structure models (Hull-White, HJM), structured product payoff "
     "design (autocallables, barriers, CPPI), Greeks of exotics, static vs dynamic hedging", 4),
    ("Derivatives (advanced): vol surface dynamics & skew trading, variance/vol swaps, dispersion, "
     "exotic options (barriers, Asians, lookbacks, digitals), correlation trading, XVA (CVA/DVA/FVA), "
     "rates derivatives (swaptions, caps/floors), gamma/vanna/volga", 4),

    # ---- ADEQUATE but refresh for variety (lower weight) ----
    ("Private equity / LBO (advanced): full value-creation bridge, debt schedule mechanics, "
     "covenant analysis, dividend recaps, management incentive equity, multiple arbitrage, "
     "continuation funds, IRR vs MOIC vs DPI nuances", 3),
    ("Fixed income (advanced): curve construction & bootstrapping, key-rate durations, OAS vs "
     "Z-spread, butterfly/curve trades, relative value, credit spread decomposition, breakevens", 3),
    ("Equity research (advanced): DCF/WACC nuance, EV/EBITDA vs P/E reconciliation, quality of "
     "earnings, accretion/dilution, sum-of-the-parts, reverse DCF, scenario-weighted targets", 2),
    ("Applied ML in finance (advanced): purged/embargoed CV, leakage, backtest overfitting & "
     "deflated Sharpe, feature/label design, regime detection, walk-forward, model risk", 3),
    ("Advanced statistics for finance: cointegration/stationarity, VaR vs Expected Shortfall, "
     "EVT for tails, Bayesian methods, bootstrap, time-series (GARCH, state-space), causal inference", 3),
    ("Portfolio construction (advanced): mean-variance instability, Black-Litterman, risk parity, "
     "factor models, robust/resampled optimization, risk budgeting, liability-driven investing", 2),

    # ---- finance-grounded dataviz (keep a thread; pillar 2) ----
    ("Finance-grounded interactive dataviz: enthralling, purposeful D3/Observable narratives "
     "(efficient frontiers, yield-curve steepeners, LBO sensitivity surfaces, attribution "
     "waterfalls, securitization waterfalls, risk dashboards) — always anchored in rigorous analysis", 3),
]

# Expand to a flat weighted cycle list.
WEIGHTED = [t for t, w in BOOST_TOPICS for _ in range(w)]
