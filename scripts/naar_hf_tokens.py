"""De tokenstromen naar de Hub, zodat een gehuurde node ze in minuten binnenhaalt.

`data/bin` staat niet in de gepubliceerde dataset: daar staat de tekst, en de
tokenstromen zijn afgeleid. Voor een run op een gehuurde kaart is dat precies
verkeerd om. Opnieuw tokeniseren op de node kost een uur GPU-huur voor werk dat
hier al gedaan is, en de uitvoer moet dan ook nog bit voor bit hetzelfde zijn
als wat hier gemeten is. Dus: uploaden wat er ligt.

Eerst `gzip -1`, want dat haalt er meer dan de helft af (gemeten: 55,7% op
rechtspraak) en op een lijn van 9 Mbit/s scheelt dat twee uur. Niveau 1 en niet
9: de winst tussen die twee is een paar procent en de tijd een veelvoud.
"""
from __future__ import annotations

import gzip
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORTEL = Path(__file__).resolve().parent.parent
BIN = WORTEL / "data" / "bin"
UIT = WORTEL / "data" / "bin-gz"
REPO = os.environ.get("TOKEN_REPO", "ToetsChecker-Research/beleg-tokens")


def _pak(naam: str) -> tuple[str, int, int]:
    bron, doel = BIN / naam, UIT / (naam + ".gz")
    if doel.exists() and doel.stat().st_mtime >= bron.stat().st_mtime:
        return naam, bron.stat().st_size, doel.stat().st_size
    tijdelijk = doel.with_suffix(".gz.bezig")
    with bron.open("rb") as i, gzip.open(tijdelijk, "wb", compresslevel=1) as o:
        shutil.copyfileobj(i, o, length=16 << 20)
    tijdelijk.replace(doel)
    return naam, bron.stat().st_size, doel.stat().st_size


def inpakken(processen: int = 6) -> None:
    UIT.mkdir(parents=True, exist_ok=True)
    namen = sorted(p.name for p in BIN.glob("*.bin"))
    print(f"inpakken: {len(namen)} bestanden met {processen} processen", flush=True)
    ruw = klein = 0
    with ProcessPoolExecutor(processen) as pool:
        for naam, a, b in pool.map(_pak, namen):
            ruw, klein = ruw + a, klein + b
            print(f"  {naam:<34} {a/1e6:8.0f} MB -> {b/1e6:7.0f} MB "
                  f"({100*b/max(a,1):4.1f}%)", flush=True)
    # Alles wat de node nodig heeft naast de stromen zelf. De tokenizer erbij,
    # want een tokenstroom zonder de codering die hem maakte is onleesbaar.
    for bron in (BIN / "meta.json", WORTEL / "tokenizer" / "boterham.json",
                 WORTEL / "data" / "instructie" / "alles.jsonl.gz"):
        shutil.copy2(bron, UIT / bron.name)
    print(f"totaal: {ruw/1e9:.1f} GB -> {klein/1e9:.1f} GB "
          f"({100*klein/max(ruw,1):.1f}%)", flush=True)


def uploaden(werkers: int = 4) -> None:
    from huggingface_hub import HfApi
    sys.path.insert(0, str(WORTEL))
    from src.data.publiceer_hf import _token
    api = HfApi(token=_token())
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    print(f"uploaden naar {REPO} (besloten)", flush=True)
    api.upload_large_folder(repo_id=REPO, repo_type="dataset",
                            folder_path=str(UIT), num_workers=werkers)
    print("klaar", flush=True)


if __name__ == "__main__":
    stap = sys.argv[1] if len(sys.argv) > 1 else "alles"
    if stap in ("alles", "inpakken"):
        inpakken()
    if stap in ("alles", "uploaden"):
        uploaden()
