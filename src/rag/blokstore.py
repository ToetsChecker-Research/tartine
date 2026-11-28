"""Miljoenen kleine records, opvraagbaar op nummer, zonder ze in te laden.

Het probleem: de index vindt passage 4.812.339 en die moet op tafel komen. Uit
een `.jsonl.gz` kan dat niet, want gzip is een stroom en heeft geen adressen;
je zou vanaf het begin moeten lezen. Alles in RAM houden kan ook niet, want de
passages samen zijn acht gigabyte tekst en de laptop heeft er zestien.

De uitweg is een oud trucje: comprimeer niet het hele bestand maar blokjes van
honderd records, en onthoud waar elk blokje begint. Opvragen kost dan één seek
en één decompressie van ~50 kB. De compressie blijft bijna zo goed als over
het hele bestand, want een blok is groot genoeg om een woordenboek op te
bouwen.

Records zijn JSON-regels. Dat is geen willekeurige keuze: JSON codeert een
regeleinde in een string als `\n` en nooit als een echt regeleinde, dus het
scheidingsteken tussen twee records kan niet per ongeluk in een record zitten.
Een passage met alinea's erin gaat er dus heelhuids doorheen.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np


class BlokSchrijver:
    """Schrijft records weg en houdt bij waar elk blok begint."""

    def __init__(self, pad: str | Path, blokgrootte: int = 128, niveau: int = 6):
        self.pad = Path(pad)
        self.pad.parent.mkdir(parents=True, exist_ok=True)
        self.blokgrootte = blokgrootte
        self.niveau = niveau
        self._f = open(self.pad.with_suffix(".bin"), "wb")
        self._buffer: list[bytes] = []
        self._offsets: list[int] = [0]
        self.n = 0

    def schrijf(self, record: dict) -> int:
        """Voegt een record toe en geeft het nummer waarop het terug te vinden is."""
        self._buffer.append(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        nummer = self.n
        self.n += 1
        if len(self._buffer) >= self.blokgrootte:
            self._leeg()
        return nummer

    def _leeg(self) -> None:
        if not self._buffer:
            return
        blok = zlib.compress(b"\n".join(self._buffer), self.niveau)
        self._f.write(blok)
        self._offsets.append(self._offsets[-1] + len(blok))
        self._buffer.clear()

    def sluit(self) -> None:
        self._leeg()
        self._f.close()
        np.save(self.pad.with_suffix(".off.npy"),
                np.asarray(self._offsets, dtype=np.int64))
        self.pad.with_suffix(".json").write_text(
            json.dumps({"records": self.n, "blokgrootte": self.blokgrootte}),
            encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.sluit()


class BlokLezer:
    """Haalt losse records op zonder het bestand in te laden.

    Er blijft één blok in de hand liggen. Passages uit hetzelfde document
    komen bij het zoeken vrijwel altijd na elkaar aan de beurt en zitten dan in
    hetzelfde blok, dus dat ene blok scheelt in de praktijk de meeste
    decompressies. Meer cache is hier niet nodig en kost wel geheugen dat het
    model straks zelf wil hebben.
    """

    def __init__(self, pad: str | Path):
        self.pad = Path(pad)
        kop = json.loads(self.pad.with_suffix(".json").read_text(encoding="utf-8"))
        self.n = kop["records"]
        self.blokgrootte = kop["blokgrootte"]
        self._offsets = np.load(self.pad.with_suffix(".off.npy"), mmap_mode="r")
        self._f = open(self.pad.with_suffix(".bin"), "rb")
        self._blok_nr = -1
        self._blok: list[bytes] = []

    def __len__(self) -> int:
        return self.n

    def haal(self, i: int) -> dict:
        if not 0 <= i < self.n:
            raise IndexError(f"record {i} bestaat niet ({self.n} records)")
        nr = i // self.blokgrootte
        if nr != self._blok_nr:
            begin = int(self._offsets[nr])
            eind = int(self._offsets[nr + 1])
            self._f.seek(begin)
            self._blok = zlib.decompress(self._f.read(eind - begin)).split(b"\n")
            self._blok_nr = nr
        return json.loads(self._blok[i % self.blokgrootte])

    def sluit(self) -> None:
        self._f.close()
