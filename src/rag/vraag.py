"""De opdrachtregel: een vraag stellen aan het corpus.

    python -m src.rag.vraag "Wat is een hamerstuk?"
    python -m src.rag.vraag                       # gesprek, regel voor regel
    python -m src.rag.vraag --zonder-model "..."  # alleen zoeken, geen GPU

Het laatste is niet alleen voor foutzoeken. De zoeker en het model zijn twee
losse dingen, en als het antwoord tegenvalt wil je weten wélke van de twee het
liet afweten: stond het er niet in (zoeken), of stond het er wel in en zag het
model het niet (lezen). Die vraag is met `--zonder-model` in één seconde
beantwoord en anders niet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.motor import VARIANT, VERANKERING, Motor  # noqa: E402
from src.rag.zoek import INDEX, Zoeker                 # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _standaard_checkpoint() -> str:
    """Het nieuwste gefinetunede checkpoint, of anders een duidelijke fout."""
    kandidaten = sorted((ROOT / "runs").glob("*/beste.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for pad in kandidaten:
        if "sft" in pad.parent.name:
            return str(pad)
    return str(kandidaten[0]) if kandidaten else ""


def toon(ant, met_context: bool, met_gedachte: bool) -> None:
    if ant.onthouden:
        print(f"\n{ant.tekst}")
        print(f"  ({ant.reden})")
        if ant.ruw and ant.ruw != ant.tekst:
            print(f"  afgekeurd antwoord: {ant.ruw}")
            if ant.ongedekt:
                print(f"  stond niet in de tekst: {', '.join(ant.ongedekt[:8])}")
    else:
        print(f"\n{ant.tekst}")
        for i, t in enumerate(ant.bronnen, 1):
            print(f"  [{i}] {t.bronregel()}")
    if met_gedachte and ant.gedachte:
        print("  gedachte:")
        for regel in ant.gedachte.split("\n"):
            print(f"    | {regel}")
    if met_context and ant.context:
        print("\n  --- context ---")
        for regel in ant.context.split("\n"):
            print(f"  | {regel}")


def alleen_zoeken(zoeker: Zoeker, vraag: str, k: int, bronnen) -> None:
    treffers = zoeker.zoek(vraag, k, bronnen)
    if not treffers:
        print("  niets gevonden")
        return
    for i, t in enumerate(treffers, 1):
        print(f"\n[{i}] {t.score:.2f}  {t.bronregel()}")
        print("    " + " ".join(t.tekst.split())[:500])


def main() -> None:
    p = argparse.ArgumentParser(description="Een vraag stellen aan het corpus")
    p.add_argument("vraag", nargs="*")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "boterham.json"))
    p.add_argument("--index", default=str(INDEX))
    p.add_argument("--k", type=int, default=8,
                   help="zoveel passages ophalen om uit te kiezen")
    p.add_argument("--passages", type=int, default=3,
                   help="zoveel passages gaan er hooguit in de context")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--bronnen", default=None,
                   help="alleen deze bronnen doorzoeken, kommagescheiden")
    p.add_argument("--drempel", type=float, default=VERANKERING,
                   help="hoeveel van het antwoord in de tekst moet staan (0 = uit)")
    p.add_argument("--dekking", type=float, default=None)
    p.add_argument("--variant", type=int, default=VARIANT,
                   help="welke sjabloon uit src/prompt.py; 0 is de canonieke "
                        "meetvorm, zie de opmerking bij motor.VARIANT")
    p.add_argument("--context", action="store_true", help="toon de context")
    p.add_argument("--gedachte", action="store_true", help="toon de redenering")
    p.add_argument("--zonder-model", action="store_true",
                   help="alleen zoeken, geen model laden")
    a = p.parse_args()

    bronnen = set(a.bronnen.split(",")) if a.bronnen else None
    vraag = " ".join(a.vraag)

    if a.zonder_model:
        zoeker = Zoeker(a.index) if a.dekking is None else Zoeker(a.index, a.dekking)
        print(zoeker, file=sys.stderr)
        if vraag:
            alleen_zoeken(zoeker, vraag, a.k, bronnen)
            return
        while True:
            try:
                regel = input("\nzoek> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if regel in ("", ":uit", ":q"):
                return
            alleen_zoeken(zoeker, regel, a.k, bronnen)
        return

    checkpoint = a.checkpoint or _standaard_checkpoint()
    if not checkpoint or not Path(checkpoint).exists():
        raise SystemExit(
            "geen checkpoint gevonden. Geef er een met --checkpoint, of "
            "gebruik --zonder-model om alleen te zoeken.")

    motor = Motor(checkpoint, a.tokenizer, a.index, dekking=a.dekking,
                  drempel=a.drempel, variant=a.variant)
    print(f"{Path(checkpoint).parent.name} | "
          f"{motor.model.num_parameters()/1e6:.0f}M params | "
          f"venster {motor.venster} tokens | {motor.zoeker}", file=sys.stderr)

    if vraag:
        toon(motor.antwoord(vraag, a.k, a.passages, a.tokens, bronnen),
             a.context, a.gedachte)
        return

    print("Stel een vraag. Leeg of :uit om te stoppen.", file=sys.stderr)
    while True:
        try:
            regel = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if regel in ("", ":uit", ":q"):
            return
        toon(motor.antwoord(regel, a.k, a.passages, a.tokens, bronnen),
             a.context, a.gedachte)


if __name__ == "__main__":
    main()
