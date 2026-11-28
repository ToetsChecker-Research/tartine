"""Model en Space naar de Hub, in één commit per repo.

    python scripts/publiceer_hub.py model --export export/boterham-0.5B-r4-proef \
        --run runs/boterham-0.5B-r4-proef --ronde 4
    python scripts/publiceer_hub.py kaart
    python scripts/publiceer_hub.py space [--openbaar]
    python scripts/publiceer_hub.py dataset --map instructie-r4 --tag v1.1 --vorige v1.0

Het model gaat naar `ToetsChecker-Research/boterham`. Voor de upload krijgt de
vorige stand een tag (`ronde-N`), zodat een eerder model met
`revision="ronde-1"` te laden blijft; de Hub bewaart de oude bestanden in de
geschiedenis, maar zonder tag weet niemand welke commit welke ronde was.

Bij de dataset gaat alleen een nieuwe map mee, met README.md en HERKOMST.json;
de rest staat al op de Hub en verandert niet. Zet eerst de map klaar met
`python -m src.data.publiceer_hf --extra-instructie ...`.

De Space staat standaard op besloten. Openbaar zetten is een aparte keuze,
want een demo is het eerste wat buitenstaanders van het model zien.

HF_TOKEN komt uit de omgeving of uit .env.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

WORTEL = Path(__file__).resolve().parents[1]
MODEL_REPO = "ToetsChecker-Research/boterham"
SPACE_REPO = "ToetsChecker-Research/boterham"
DATASET_REPO = "ToetsChecker-Research/beleg"
DATASET_MAP = WORTEL / "export" / "dataset"
NATIEF = ("beste.pt", "config.json", "log.csv")
# De figuren die de modelkaart toont, uit scripts/grafieken.py.
FIGUREN = ("fig1-voortrainen", "fig3-euroeval", "fig5-kosten", "fig6-scorebord",
           "fig7-uitstoot", "fig8-corpus")


def opnieuw(f, *args, pogingen: int = 8, **kw):
    """Een Hub-aanroep met herhaalpogingen.

    Vanaf deze laptop verbreekt de Hub geregeld de verbinding
    (WinError 10054), ook midden in een upload. Een nieuwe poging is
    goedkoop: xet uploadt alleen de stukken die nog niet binnen zijn.
    """
    for i in range(pogingen):
        try:
            return f(*args, **kw)
        except Exception as e:  # noqa: BLE001
            status = getattr(getattr(e, "response", None), "status_code", None)
            if i == pogingen - 1 or (status is not None and 400 <= status < 500):
                raise
            wacht = min(60, 5 * 2 ** i)
            print(f"  {type(e).__name__}: {str(e)[:120]}; opnieuw over {wacht} s")
            time.sleep(wacht)


def token() -> str:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    env = WORTEL / ".env"
    if env.exists():
        for regel in env.read_text(encoding="utf-8").splitlines():
            if regel.startswith("HF_TOKEN="):
                return regel.split("=", 1)[1].strip().strip('"')
    sys.exit("Geen HF_TOKEN in de omgeving en niet in .env")


def kaart_ops() -> list[CommitOperationAdd]:
    ops = [CommitOperationAdd("README.md", str(WORTEL / "hub" / "model" / "README.md"))]
    ops += [CommitOperationAdd(f"figuren/{f}.png", str(WORTEL / "docs" / "figuren" / f"{f}.png"))
            for f in FIGUREN]
    return ops


def kaart(api: HfApi) -> None:
    info = opnieuw(api.create_commit, MODEL_REPO, operations=kaart_ops(),
                   commit_message="Modelkaart en figuren")
    print(f"kaart op {info.commit_url}")


def model(api: HfApi, export: Path, run: Path, ronde: int, vorige: str | None) -> None:
    if vorige:
        tags = {t.name for t in opnieuw(api.list_repo_refs, MODEL_REPO).tags}
        if vorige not in tags:
            opnieuw(api.create_tag, MODEL_REPO, tag=vorige,
                           tag_message=f"Stand voor ronde {ronde}")
            print(f"tag {vorige} gezet op de huidige stand")

    ops = [CommitOperationAdd(f.name, str(f)) for f in sorted(export.iterdir())
           if f.is_file() and f.name != "README.md"]
    ops += kaart_ops()
    ops += [CommitOperationAdd(f"ronde{ronde}/{n}", str(run / n)) for n in NATIEF]
    for o in ops:
        print(f"  {o.path_in_repo}")
    info = opnieuw(api.create_commit, MODEL_REPO, operations=ops,
                             commit_message=f"Ronde {ronde}: {run.name}")
    opnieuw(api.create_tag, MODEL_REPO, tag=f"ronde-{ronde}", revision=info.oid,
                   tag_message=f"Ronde {ronde}: {run.name}", exist_ok=True)
    print(f"model op {info.commit_url}")


def dataset(api: HfApi, map_naam: str, tag: str, vorige: str | None) -> None:
    if vorige:
        tags = {t.name for t in opnieuw(api.list_repo_refs, DATASET_REPO,
                                        repo_type="dataset").tags}
        if vorige not in tags:
            opnieuw(api.create_tag, DATASET_REPO, repo_type="dataset", tag=vorige,
                    tag_message=f"Stand voor {map_naam}")
            print(f"tag {vorige} gezet op de huidige stand")
    bestanden = sorted((DATASET_MAP / map_naam).rglob("*.parquet"))
    if not bestanden:
        sys.exit(f"Niets in {DATASET_MAP / map_naam}")
    ops = [CommitOperationAdd(f.relative_to(DATASET_MAP).as_posix(), str(f))
           for f in bestanden]
    ops += [CommitOperationAdd(n, str(DATASET_MAP / n))
            for n in ("README.md", "HERKOMST.json")]
    print(f"  {len(bestanden)} parquetbestanden in {map_naam}/, plus README.md en HERKOMST.json")
    info = opnieuw(api.create_commit, DATASET_REPO, repo_type="dataset", operations=ops,
                   commit_message=f"{map_naam} erbij")
    opnieuw(api.create_tag, DATASET_REPO, repo_type="dataset", tag=tag,
            revision=info.oid, tag_message=f"{map_naam} erbij", exist_ok=True)
    print(f"dataset op {info.commit_url}")


def space(api: HfApi, openbaar: bool, repo: str = SPACE_REPO) -> None:
    opnieuw(api.create_repo, repo, repo_type="space", space_sdk="gradio",
                    private=not openbaar, exist_ok=True)
    opnieuw(api.update_repo_settings, repo, repo_type="space", private=not openbaar)
    map_ = WORTEL / "hub" / "space"
    ops = [CommitOperationAdd(f.name, str(f)) for f in sorted(map_.iterdir())
           if f.is_file() and f.suffix in (".py", ".md", ".txt", ".json")]
    info = opnieuw(api.create_commit, repo, repo_type="space", operations=ops,
                             commit_message="Space bijgewerkt")
    print(f"space op {info.commit_url} ({'openbaar' if openbaar else 'besloten'})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="wat", required=True)
    m = sub.add_parser("model")
    m.add_argument("--export", type=Path, required=True)
    m.add_argument("--run", type=Path, required=True)
    m.add_argument("--ronde", type=int, required=True)
    m.add_argument("--vorige", default=None,
                   help="tag voor de huidige stand vóór de upload, bv. ronde-1")
    sub.add_parser("kaart", help="alleen README.md en de figuren van het model")
    d = sub.add_parser("dataset")
    d.add_argument("--map", required=True, help="map onder export/dataset, bv. instructie-r4")
    d.add_argument("--tag", required=True)
    d.add_argument("--vorige", default=None)
    s = sub.add_parser("space")
    s.add_argument("--openbaar", action="store_true")
    s.add_argument("--repo", default=SPACE_REPO,
                   help="Gradio-Spaces op gratis cpu-basic vragen sinds 13-11-2026 (402) "
                        "een Team-abonnement onder een organisatie en PRO onder een "
                        "persoonlijk account; alleen statische Spaces zijn gratis")
    a = p.parse_args()

    api = HfApi(token=token())
    if a.wat == "model":
        model(api, a.export, a.run, a.ronde, a.vorige)
    elif a.wat == "kaart":
        kaart(api)
    elif a.wat == "dataset":
        dataset(api, a.map, a.tag, a.vorige)
    else:
        space(api, a.openbaar, a.repo)


if __name__ == "__main__":
    main()
