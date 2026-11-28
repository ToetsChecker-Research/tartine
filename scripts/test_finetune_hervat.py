"""Bewijst dat een hervatte finetuning de data vervolgt in plaats van herhaalt.

Aanleiding: tot 21-10-2026 begon `finetune.py` na een herstart de epoch weer
vooraan. Een run die in stukken draait (de laptop 's nachts aan, overdag dicht)
zag zo steeds dezelfde eerste batches en de staart van de epoch nooit. Dit test
`stroom()` op een zelfgemaakte set, dus zonder GPU en zonder echte data.
"""
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import finetune as F  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


rng = np.random.default_rng(0)
n = 3000
lengtes = rng.integers(20, 900, size=n).astype(np.int32)
offsets = np.concatenate([[0], np.cumsum(lengtes[:-1])]).astype(np.int64)
data = F.InstructieSet(np.zeros(int(lengtes.sum()), dtype=np.int32), offsets, lengtes,
                       (lengtes // 2).astype(np.int32), np.zeros(n, dtype=np.int8), ["x"])
cfg = F.FinetuneConfig(micro_tokens=2048, max_micro_batch=16)

per_epoch = len(F.maak_batches(data, cfg, np.random.default_rng(cfg.seed + 100)))
for overslaan in (0, 7, per_epoch - 1, per_epoch, per_epoch + 13):
    vers = list(itertools.islice(F.stroom(data, cfg), overslaan, overslaan + 40))
    hervat = list(itertools.islice(F.stroom(data, cfg, overslaan=overslaan), 40))
    gelijk = all(a[1] == b[1] and np.array_equal(a[0], b[0]) for a, b in zip(vers, hervat))
    check(f"hervat na {overslaan} micro-batches", gelijk and len(vers) == len(hervat) == 40,
          f"(epoch van {per_epoch} micro-batches)")

eerste = list(itertools.islice(F.stroom(data, cfg), per_epoch))
gezien = np.sort(np.concatenate([b for b, _ in eerste]))
check("een epoch ziet elk voorbeeld precies één keer", np.array_equal(gezien, np.arange(n)))

sys.exit(0 if ok else 1)
