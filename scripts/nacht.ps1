# De hele keten achter elkaar, bedoeld om 's nachts te laten lopen.
#
#   1. corpus herbouwen        alle opgehaalde bronnen door de schoonmaak
#   2. tokenizer opnieuw       op het nieuwe, veel grotere corpus
#   3. tokenstromen            schoon corpus -> uint16 memmaps
#   4. pretraining             boterham-lite-v2, vanaf nul
#
# Uitvoer gaat naar dit venster en nergens anders. De eerste versie van dit
# script leidde elke stap om naar een logbestand met `*>`, en dat is in
# PowerShell 5.1 een valkuil: stderr van een native programma wordt dan in
# ErrorRecords verpakt, waarna $ErrorActionPreference = "Stop" de keten afbreekt
# terwijl de zestien werkers gewoon doorliepen. Resultaat op 17-08-2026 01:07:
# data/schoon geleegd, keten dood, niemand die het merkte. Dus: niet omleiden.
#
# Stap 2 vervangt tokenizer/boterham.json en maakt daarmee elk bestaand
# checkpoint onbruikbaar, want de embeddings hangen aan token-id's. De oude
# tokenizer wordt daarom eerst bewaard als tokenizer/boterham-v1.json.
#
# Onderbreken mag met Ctrl+C. Stap 2 en 3 beginnen bij een herstart opnieuw en
# stap 4 pakt op waar hij gebleven was. Stap 1 doet geen van beide: liggen er
# nog deelbestanden van een afgebroken bouw, dan weigert bouw_corpus.py te
# beginnen in plaats van ze weg te gooien. Dat is met opzet, want dat weggooien
# kostte op 25-08-2026 negen uur werk. Verder gaan doe je met de hand:
# scripts/herstel_delen.py --deel N voor elk deel, dan bouw_corpus.py --hervat.

Set-Location $PSScriptRoot\..
$begin = Get-Date
Write-Host "=== boterham nachtscript, gestart $($begin.ToString('dd-MM-yyyy HH:mm')) ===" -ForegroundColor Cyan

function Stap($nummer, $naam, $blok) {
    $t = Get-Date
    Write-Host ""
    Write-Host "--- stap $nummer : $naam  ($($t.ToString('HH:mm:ss')))" -ForegroundColor Cyan
    & $blok
    if ($LASTEXITCODE -ne 0) {
        Write-Host "MISLUKT bij stap $nummer ($naam), exit $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    Write-Host ("--- klaar in {0:hh\:mm\:ss}" -f ((Get-Date) - $t)) -ForegroundColor DarkGray
}

Stap 1 "corpus herbouwen" { python -u scripts/bouw_corpus.py }

if (Test-Path tokenizer\boterham.json) {
    Copy-Item tokenizer\boterham.json tokenizer\boterham-v1.json -Force
    Write-Host "oude tokenizer bewaard als tokenizer\boterham-v1.json" -ForegroundColor DarkGray
}

Stap 2 "tokenizer" { python -u src/build_tokenizer.py }
Stap 3 "tokenstromen" { python -u -m src.data.tokenize_corpus }

# wsd-schema: de learning rate blijft vlak tot 85% van de stappen, dus dit
# aantal mag later omhoog zolang je voor stap 10.200 stopt. Onderbreken en
# hervatten kost niets, want optimizerstaat en positie in het schema gaan mee.
Stap 4 "pretraining" { python -u train.py --preset lite --naam boterham-lite-v2 --steps 12000 --opnieuw }

Write-Host ""
Write-Host ("=== klaar $(Get-Date -Format 'HH:mm'), totaal {0:hh\:mm}" -f ((Get-Date) - $begin)) -ForegroundColor Cyan
