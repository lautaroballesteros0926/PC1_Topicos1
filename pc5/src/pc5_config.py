"""Rutas y parametros fijos de la PC5 (no se llama config.py para no tapar el config de la PC3).

La PC5 congela la configuracion SELECCIONADA en la PC4: A (workflow W0 de la PC3, commit 71fc880), elegida frente a B
en el commit evaluado de la PC4 (94dcf97). Se importa de ../pc4/src, ../pc3/src y ../parcial/src sin modificarlos.
"""
from __future__ import annotations

import sys
from pathlib import Path

PC5 = Path(__file__).resolve().parents[1]
REPO = PC5.parent
DATA, RESULTS, TRACES = PC5 / "data", PC5 / "results", PC5 / "results" / "traces"
for p in (REPO / "pc4" / "src", REPO / "pc3" / "src", REPO / "parcial" / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import pc4_config  # noqa: E402

read_jsonl, write_jsonl, sha256_12 = pc4_config.read_jsonl, pc4_config.write_jsonl, pc4_config.sha256_12
PC4_EVALUATED_COMMIT = "94dcf97d5ac8a3d431d0eef6e529e5fbd5656ec8"
FROZEN = "A_baseline_W0"          # configuracion seleccionada en la PC4
C_REF, LAMBDA = pc4_config.C_REF, pc4_config.LAMBDA
DETERMINISM_REPEATS = 3           # comprobacion de determinismo (no es pass^3: el sistema no es estocastico)

# Transferencia (deteccion de cambios): parametros de libro, fijados ANTES de mirar los episodios; no se ajustan.
CUSUM = {"k": 0.5, "h": 4.0, "sigma_window": 60, "pre_onset_days": 60, "post_onset_days": 20, "ticker": "SPY"}
