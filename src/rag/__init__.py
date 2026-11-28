"""Ophalen en antwoorden: het corpus als geheugen, het model als lezer.

Waarom dit er is. Boterham-lite heeft 100 miljoen parameters. Daar past het
Nederlands wel in maar de feiten niet, en een klein model dat toch een feit
moet noemen verzint er een. Dat is precies de fout die dit project wil uitroeien.

De uitweg is niet een groter model maar een ander werkverdeling: de feiten
staan in het corpus dat we al hebben, en het model hoeft alleen te lezen wat
we erbij zoeken. Dat is ook exact de taak waar de finetuning op traint
(extractief antwoorden uit een meegeleverde context, en "Ik weet dit niet."
zeggen als het er niet in staat), dus er komt geen enkele nieuwe vorm bij die
het model nog nooit gezien heeft.

De onderdelen:

    tekst.py       woorden en passages: hoe tekst in stukken gaat
    blokstore.py   een leesbaar-op-index bestand voor miljoenen passages
    bouw_index.py  het corpus in een omgekeerde index (BM25)
    zoek.py        de index bevragen
    motor.py       zoeken, vragen, en controleren dat het antwoord er stond
    vraag.py       de opdrachtregel
"""
