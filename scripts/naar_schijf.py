"""Verhuist een datamap naar een externe schijf en laat een junction achter.

Waarom een junction en geen instelling
--------------------------------------
De voor de hand liggende oplossing is een omgevingsvariabele: `BOTERHAM_DATA`
die naar de externe schijf wijst. Die is hier verkeerd, want ruim dertig
bestanden in deze repo schrijven `ROOT / "data" / ...` rechtstreeks op. Een
variabele die de helft van de code negeert is erger dan geen variabele: dan
staat de ene helft van het corpus op de ene schijf en de andere helft op de
andere, en dat merk je pas als er iets ontbreekt.

Een junction lost het op één laag lager op. Windows stuurt élke bestandsopdracht
op `data\\raw\\dumps` door naar de echte map op de externe schijf, ongeacht welk
programma het vraagt. Voor Python, git en de verkenner is het gewoon een map.
Er zijn geen adminrechten voor nodig (dat geldt wel voor symlinks, `mklink /D`,
en daarom is dit `mklink /J`).

Wat je ervoor terugkrijgt en wat het kost
-----------------------------------------
Terug: de 25 GB van de enwiki-dump, en straks meer, staat niet meer op de
systeemschijf. Kosten: is de schijf niet aangesloten, dan is de map er niet en
valt een fetcher om met een IO-fout in plaats van netjes te wachten. Dat is te
overzien zolang je weet dat het zo werkt, en daarom meldt `--controleer` het.

Wat je hier NIET in moet stoppen: `data/schoon` en `data/bin` zolang je traint.
Die worden per stap gelezen en een externe schijf via USB haalt de doorvoer niet
die de GPU vraagt. Ruwe dumps en archieven zijn wél goede kandidaten: die worden
één keer sequentieel gelezen.

Gebruik
-------
    python scripts/naar_schijf.py --controleer
    python scripts/naar_schijf.py data/raw/dumps --schijf E:\\boterham
    python scripts/naar_schijf.py data/raw/dumps --terug
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Mappen die veilig naar een externe schijf kunnen: groot, en ze worden
# hoogstens één keer per corpusbouw sequentieel gelezen.
GESCHIKT = ["data/raw/dumps", "data/raw", "data/corpus", "data/instructie",
            "data/state/euroeval-cache", ".euroeval_cache"]
# Mappen die er niet heen moeten, met de reden erbij.
ONGESCHIKT = {
    "data/bin": "wordt per trainingsstap gelezen; USB haalt de doorvoer niet",
    "data/schoon": "wordt per corpusbouw en per generator meermaals gelezen",
    "runs": "checkpoints worden tijdens de training weggeschreven",
}


def _is_junction(pad: Path) -> bool:
    """True als dit pad een junction of symlink is en geen echte map."""
    if not pad.exists() and not pad.is_symlink():
        return False
    try:
        return bool(os.readlink(pad))
    except OSError:
        return False


def _doel_van(pad: Path) -> str:
    try:
        return os.readlink(pad)
    except OSError:
        return "?"


def _mb(pad: Path) -> int:
    if not pad.exists():
        return 0
    return sum(f.stat().st_size for f in pad.rglob("*") if f.is_file()) // (1 << 20)


def controleer() -> None:
    print(f"{'map':<32}{'stand':<14}{'MB':>8}  doel")
    for naam in GESCHIKT + list(ONGESCHIKT):
        pad = ROOT / naam
        if _is_junction(pad):
            doel = Path(_doel_van(pad))
            stand = "junction" if doel.exists() else "JUNCTION KAPOT"
            print(f"{naam:<32}{stand:<14}{_mb(pad):>8,}  {doel}")
        elif pad.exists():
            print(f"{naam:<32}{'lokaal':<14}{_mb(pad):>8,}")
        else:
            print(f"{naam:<32}{'bestaat niet':<14}")
    print("\nNiet verplaatsen, en waarom:")
    for naam, reden in ONGESCHIKT.items():
        print(f"  {naam:<16}{reden}")


def verplaats(relatief: str, schijf: Path) -> None:
    bron = ROOT / relatief
    if relatief in ONGESCHIKT:
        raise SystemExit(f"{relatief} hoort niet op een externe schijf: "
                         f"{ONGESCHIKT[relatief]}")
    if _is_junction(bron):
        raise SystemExit(f"{relatief} is al een junction naar {_doel_van(bron)}")
    if not bron.exists():
        raise SystemExit(f"{bron} bestaat niet.")
    if not schijf.exists():
        raise SystemExit(f"{schijf} bestaat niet. Schijf aangesloten?")

    doel = schijf / relatief.replace("/", os.sep)
    if doel.exists() and any(doel.iterdir()):
        raise SystemExit(f"{doel} bestaat al en is niet leeg.")

    nodig = _mb(bron)
    vrij = shutil.disk_usage(schijf).free // (1 << 20)
    print(f"  {relatief}: {nodig:,} MB")
    print(f"  {schijf}: {vrij:,} MB vrij")
    if vrij < nodig * 1.05:
        raise SystemExit("  Te weinig ruimte op de doelschijf.")

    doel.parent.mkdir(parents=True, exist_ok=True)
    print("  verplaatsen...", flush=True)
    shutil.move(str(bron), str(doel))

    # Controleren vóór de junction: is er onderweg iets misgegaan, dan staat de
    # data nog ergens en is er geen link die naar niets wijst.
    verplaatst = _mb(doel)
    if verplaatst < nodig:
        raise SystemExit(
            f"  !! {verplaatst:,} MB aangekomen van {nodig:,} MB. Niets gelinkt; "
            f"de data staat in {doel}.")

    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(bron), str(doel)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"  !! mklink mislukte: {r.stderr.strip() or r.stdout.strip()}\n"
                         f"     De data staat in {doel} en is met de hand terug te zetten.")
    print(f"  {bron} -> {doel}")
    print(f"  {verplaatst:,} MB van de systeemschijf af.")


def terug(relatief: str) -> None:
    bron = ROOT / relatief
    if not _is_junction(bron):
        raise SystemExit(f"{relatief} is geen junction.")
    doel = Path(_doel_van(bron))
    if not doel.exists():
        raise SystemExit(f"Het doel {doel} is er niet. Schijf aangesloten?")
    nodig = _mb(doel)
    vrij = shutil.disk_usage(ROOT).free // (1 << 20)
    if vrij < nodig * 1.05:
        raise SystemExit(f"Te weinig ruimte: {nodig:,} MB nodig, {vrij:,} MB vrij.")
    bron.unlink()                       # de junction zelf, niet de inhoud
    print("  terugzetten...", flush=True)
    shutil.move(str(doel), str(bron))
    print(f"  {nodig:,} MB terug in {bron}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("map", nargs="?", help=f"bijvoorbeeld: {' '.join(GESCHIKT[:3])}")
    p.add_argument("--schijf", type=Path, help=r"doelmap, bijvoorbeeld E:\boterham")
    p.add_argument("--terug", action="store_true", help="haal de map terug naar hier")
    p.add_argument("--controleer", action="store_true", help="toon de stand")
    a = p.parse_args()

    if sys.platform != "win32":
        raise SystemExit("Dit script gebruikt mklink en werkt alleen op Windows.")
    if a.controleer or not a.map:
        controleer()
    elif a.terug:
        terug(a.map.replace("\\", "/").rstrip("/"))
    elif a.schijf:
        verplaats(a.map.replace("\\", "/").rstrip("/"), a.schijf)
    else:
        raise SystemExit("Geef --schijf mee, of --terug, of --controleer.")
