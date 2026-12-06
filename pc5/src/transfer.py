"""Transferencia hacia DETECCION DE CAMBIOS TEMPORALES (piloto de factibilidad, 3 casos).

Pregunta tecnica: un detector secuencial de cambios (CUSUM de Page, 1954) sobre retornos diarios estandarizados,
¿avisa ANTES que la regla de severidad de la PC1 (ventanas fijas de 5 y 20 dias) del inicio de un episodio, y con
cuantas falsas alarmas en los 60 dias habiles previos?

Reutiliza: CSV de precios de la PC1 y la regla `risk_rules` del parcial (baseline, aplicada dia a dia).
Supuestos nuevos: sin cambio, los retornos estandarizados por la volatilidad de los 60 dias anteriores son ~N(0,1);
el inicio de cada episodio se toma del TEXTO del corpus (no del sistema). k y h son valores de libro, fijados antes.

    CUSUM a la baja:  z_t = r_t / sigma_{t-1};  S_t = max(0, S_{t-1} - z_t - k);  alarma si S_t > h (luego S = 0)
    Regla PC1:        alarma si la severidad del dia es medium o high

Metricas por caso: retraso (dias habiles desde el inicio hasta la primera alarma en o despues del inicio) y
falsas alarmas (dias de alarma de la regla / alarmas del CUSUM en los 60 dias habiles previos al inicio).

    python src/transfer.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import pc5_config as C
from risk_rules import compute_features, label_from_score, score_parts   # parcial/src

EPISODES = [  # inicio tomado del corpus (passage citado), no de los datos ni del sistema
    {"case": "X1", "episode": "COVID-19 2020", "onset": "2020-02-24", "source": "D01-P04",
     "evidence": "On Monday, 24 February 2020, the Dow ... dropped more than 3%"},
    {"case": "X2", "episode": "carry trade 2024", "onset": "2024-08-02", "source": "D20-P04",
     "evidence": "the news acted as a catalyst for an equity market correction, with the S&P 500 losing 1.8%"},
    {"case": "X3", "episode": "aranceles 2025", "onset": "2025-04-03", "source": "D05-P06",
     "evidence": "On April 3 ... The S&P 500 lost 4.84% of its value"},
]


def load_close(ticker: str) -> pd.Series:
    df = pd.read_csv(C.REPO / "parcial" / "data" / "prices" / f"{ticker}.csv", parse_dates=["Date"])
    return df.set_index("Date")["Close"].astype(float)


def rule_alarms(close: pd.Series) -> pd.Series:
    f = compute_features(close)
    lab = [label_from_score(sum(score_parts(v, d, r).values())) if not np.isnan([v, d, r]).any() else "low"
           for v, d, r in zip(f.vol20, f.dd20, f.ret5)]
    return pd.Series([x in ("medium", "high") for x in lab], index=close.index)


def cusum_alarms(close: pd.Series, k: float, h: float, win: int) -> tuple[pd.Series, pd.Series]:
    r = np.log(close).diff()
    sigma = r.rolling(win).std().shift(1)
    z = (r / sigma).fillna(0.0)
    s, stat, alarm = 0.0, [], []
    for zt in z:
        s = max(0.0, s - zt - k)
        fired = s > h
        alarm.append(fired)
        stat.append(s)
        if fired:
            s = 0.0
    return pd.Series(alarm, index=close.index), pd.Series(stat, index=close.index)


def first_after(alarms: pd.Series, onset: pd.Timestamp, post: int) -> int | None:
    days = alarms.index[alarms.index >= onset][: post + 1]
    hits = [i for i, d in enumerate(days) if alarms[d]]
    return hits[0] if hits else None


def main() -> None:
    p = C.CUSUM
    close = load_close(p["ticker"])
    rule = rule_alarms(close)
    cus, stat = cusum_alarms(close, p["k"], p["h"], p["sigma_window"])
    rows, series = [], []
    for ep in EPISODES:
        onset = pd.Timestamp(ep["onset"])
        assert onset in close.index, ep
        i0 = close.index.get_loc(onset)
        pre = close.index[i0 - p["pre_onset_days"]: i0]
        rows.append({**ep, "ticker": p["ticker"],
                     "rule_delay_days": first_after(rule, onset, p["post_onset_days"]),
                     "cusum_delay_days": first_after(cus, onset, p["post_onset_days"]),
                     "rule_false_alarm_days_pre": int(rule[pre].sum()),
                     "cusum_false_alarms_pre": int(cus[pre].sum()),
                     "rule_alarm_days_post": int(rule[close.index[i0: i0 + p["post_onset_days"] + 1]].sum())})
        win = close.index[i0 - p["pre_onset_days"]: i0 + p["post_onset_days"] + 1]
        series.append(pd.DataFrame({"case": ep["case"], "date": win, "t": np.arange(len(win)) - p["pre_onset_days"],
                                    "close": close[win].values, "rule_alarm": rule[win].values,
                                    "cusum_alarm": cus[win].values, "cusum_stat": stat[win].values}))
    out = C.RESULTS / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "transfer_cases.csv", index=False)
    pd.concat(series).to_csv(out / "transfer_series.csv", index=False)
    (out / "transfer_config.json").write_text(json.dumps({"cusum": p, "episodes": EPISODES}, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
    print(res.drop(columns=["evidence"]).to_string(index=False))


if __name__ == "__main__":
    main()
