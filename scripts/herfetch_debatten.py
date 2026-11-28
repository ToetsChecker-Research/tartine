"""Haalt de Handelingen opnieuw op, nu met de sprekerslabels erin.

Waarom dit een eigen script is en niet gewoon `fetch_koop handelingen`: de
bestaande oogst moet opzij voordat de nieuwe begint, en dat is precies de stap
die je bij de hand niet wilt doen. `fetch_koop` slaat over wat in de ledger
staat, dus zonder die stap haalt hij nul documenten op en ziet dat eruit als
succes.

Wat er opzij gaat, gaat opzij en niet weg. `data/corpus/handelingen.jsonl.gz`
is 507 MB die uren gekost hebben; als de nieuwe oogst halverwege klapt is de
oude er nog. Hij verhuist naar `data/raw/` en niet naar een `.oud`-naam in
`data/corpus/`, want `bouw_corpus.py` pakt daar élk `*.jsonl.gz` op en zou
anders elk debat twee keer in het corpus zetten.

Aanleiding (gemeten 19-08-2026): de KOOP-XML zet de
sprekersaanduiding in losse velden (`<aanspr>`, `<naam>`, `<partij>`) en de
oude boomwandeling plakte die aan de eerste zin vast. 2.230 van de 6.425 Handelingen-documenten in
`data/schoon` (34,7%) begonnen daardoor met een regel die geen Nederlands is.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import fetch_koop                          # noqa: E402
from src.data.common import CORPUS_DIR, STATE_DIR        # noqa: E402
from src.wakker import blijf_wakker                      # noqa: E402

RUW_DIR = ROOT / "data" / "raw"
STEMPEL = time.strftime("%d-%m")

# Alleen handelingen. `kamerdebatten` komt uit `fetch_tweedekamer.py` en die
# fetcher bouwt zijn sprekerslabels al zelf op uit de <sprekers>-blokken; op
# 19-08 nagemeten in `data/schoon`: handelingen 2.230 van 6.425 documenten met
# een platgeslagen beurt (34,7%), kamerdebatten 0 van 1.988. Die bron hoeft dus
# niet opnieuw, en hem toch meenemen zou uren kosten voor niets.
TAKEN = [("handelingen", 40_000)]


def opzij(collectie: str) -> bool:
    """Zet ledger en uitvoer van deze collectie apart. False als er niets stond."""
    ledger = STATE_DIR / f"koop_{collectie}.ids"
    uit = CORPUS_DIR / f"{collectie}.jsonl.gz"
    iets = False

    if uit.exists():
        RUW_DIR.mkdir(parents=True, exist_ok=True)
        doel = RUW_DIR / f"{collectie}-voor-sprekerfix-{STEMPEL}.jsonl.gz"
        shutil.move(str(uit), str(doel))
        print(f"  {uit.name} -> {doel} ({doel.stat().st_size/1e6:.0f} MB)")
        iets = True
    if ledger.exists():
        doel = ledger.with_suffix(f".ids.voor-sprekerfix-{STEMPEL}")
        shutil.move(str(ledger), str(doel))
        print(f"  {ledger.name} -> {doel.name}")
        iets = True
    return iets


def wacht_op(logpad: Path, klaarwoord: str = "KLAAR", tik: int = 60) -> None:
    """Blijft hangen tot het lopende oogstproces zijn slotwoord schrijft.

    Op de log kijken en niet op de PID: dit script wordt zelf op de achtergrond
    weggezet en overleeft de shell die het startte, dus een procestabel die
    ondertussen verandert is geen betrouwbaar houvast. Het slotwoord staat er
    pas als de laatste collectie klaar is.
    """
    if not logpad.exists():
        return
    gewacht = 0
    while klaarwoord not in logpad.read_text(encoding="utf-8", errors="replace")[-4000:]:
        time.sleep(tik)
        gewacht += tik
        if gewacht % 900 == 0:
            print(f"  wacht op {logpad.name}: {gewacht//60} minuten", flush=True)
    print(f"  {logpad.name} is klaar na {gewacht//60} minuten wachten", flush=True)


if __name__ == "__main__":
    blijf_wakker("boterham-herfetch-debatten")

    if "--nu" not in sys.argv:
        print("Wachten tot de lopende KOOP-oogst klaar is...", flush=True)
        wacht_op(STATE_DIR / "koop_herstart.log")

    for collectie, doel in TAKEN:
        print(f"\n{'='*70}\n{collectie}\n{'='*70}", flush=True)
        if not opzij(collectie):
            print("  niets om opzij te zetten; dit is een eerste oogst")
        try:
            fetch_koop.haal_op(collectie, doel=doel or 20_000, workers=14)
        except Exception:
            import traceback
            traceback.print_exc()
    print("\nKLAAR")
