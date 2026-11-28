"""Snelle, GPU-loze regressietests voor de DDP-rekenregels van finetune.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import finetune  # noqa: E402


def main() -> None:
    batches = [np.array([i]) for i in range(23)]
    delen = [finetune.verdeel_batches(batches, rang=r, wereld=4) for r in range(4)]
    ids = [[int(b[0]) for b in deel] for deel in delen]
    plat = [i for deel in ids for i in deel]
    assert sorted(plat) == list(range(23)), plat
    assert len(plat) == len(set(plat)), "DDP-rangen zien overlappende batches"
    print("1. batchshards disjunct en volledig  ok")

    enkel = finetune.optimizerstappen(2, 29_725, 11, wereld=1)
    vier = finetune.optimizerstappen(2, 29_725, 3, wereld=4)
    assert enkel == 5_404
    assert vier == 4_954
    assert abs((vier * 3 * 4) / 29_725 - 2) < 0.001
    print("2. epochbudget schaalt met wereld     ok")

    # Vier rangen zien verschillende aantallen antwoordtokens. DDP middelt hun
    # gradienten; daarom moeten de lokale factoren samen precies WERELD zijn.
    tokens = [[10, 20], [8, 12], [40], [5, 5, 5]]
    totaal = sum(sum(r) for r in tokens)
    factoren = [finetune.ddp_lossfactor(n, totaal, wereld=4)
                for rang in tokens for n in rang]
    assert abs(sum(factoren) / 4 - 1.0) < 1e-12
    print("3. globale antwoordtokenweging klopt  ok")

    print("\nalles goed")


if __name__ == "__main__":
    main()
