"""Schrijft DATASHEET.md over het hele corpus, ook na een aanvulbouw.

De bouw schreef de datasheet alleen aan het eind van een volle bouw. Een
aanvulbouw (`bouw_corpus.py --aanvullen`) laat de bestaande shards staan en
rapporteert alleen over het nieuwe deel, dus de datasheet bleef achter op het
corpus: op 16-09-2026 stond hij op 1.281.892 documenten terwijl er 4.226.656 in
`data/schoon` lagen. Een bewijsstuk dat niet met het bewezene overeenkomt is
geen bewijsstuk.

Dit script telt alle rapporten in `data/state` bij elkaar op en schrijft
daaruit. Het staat los van de bouw, dus het kan ook draaien als er niets
gebouwd is: na een handmatige ingreep, na het weghalen van een bron, of gewoon
om te controleren wat er nu eigenlijk ligt.

    python scripts/schrijf_datasheet.py
    python scripts/schrijf_datasheet.py --controleer   # ook de shards nalopen
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.build_corpus import (_schrijf_datasheet,  # noqa: E402
                                   afwijkende_collecties,
                                   controleer_tegen_shards,
                                   rapporten_op_schijf, voeg_rapporten_samen)


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="DATASHEET.md schrijven over het hele corpus")
    p.add_argument("--controleer", action="store_true",
                   help="de shards in data/schoon nalopen en afwijkingen melden "
                        "(leest het hele corpus, duurt minuten)")
    p.add_argument("--droog", action="store_true",
                   help="alleen de getallen tonen, niets schrijven")
    a = p.parse_args()

    paden = rapporten_op_schijf()
    print("Rapporten:")
    for pad in paden:
        print(f"  {pad.name}")
    s = voeg_rapporten_samen(paden)
    print(f"\n{s['documenten']:,} documenten | {s['tekens']/1e9:.2f} miljard tekens "
          f"| ~{s['geschatte_tokens']/1e9:.2f} miljard tokens | {s['shards']} shards "
          f"| {len(s['bronnen'])} bronnen")

    # Het veld `collection` in de shards wordt bij het schrijven uit de bron
    # afgeleid, dus een bron die toen niet in de tabel stond draagt nu een
    # verkeerd label. Dat hoort in de datasheet te staan zolang het zo is.
    s["collectie_afwijkingen"] = afwijkende_collecties()
    for bron, (hoort, labels) in sorted(s["collectie_afwijkingen"].items()):
        print(f"  let op: {bron} hoort in {hoort}, staat in de shards als "
              f"{', '.join(sorted(labels))}")

    if a.controleer:
        klachten = controleer_tegen_shards(s)
        if klachten:
            print("\nAfwijkingen tussen de rapporten en de shards:")
            for k in klachten:
                print(f"  {k}")
        else:
            print("\nDe shards komen precies overeen met de rapporten.")

    if a.droog:
        print("\nDroge run, DATASHEET.md niet aangeraakt.")
        return 0
    _schrijf_datasheet(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
