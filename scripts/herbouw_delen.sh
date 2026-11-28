#!/usr/bin/env bash
# Bouwt de delen opnieuw die door de reparatieronde van 05/06-09-2026 zijn
# geraakt. De rest van de mix staat al op schijf en verandert niet.
#
# BOTERHAM_SCHOON wijst naar de shardmap; zie de bouwers. Zonder die variabele
# leest hij `data/schoon`, en dat is de gewone plek.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

draai() {
  naam=$1; shift
  echo "=== $naam ==="
  if python -u "$@" > "logs/herbouw-$naam.log" 2>&1; then
    tail -n 12 "logs/herbouw-$naam.log"
    echo "  $naam: klaar"
  else
    echo "  $naam: MISLUKT, zie logs/herbouw-$naam.log"
    tail -n 5 "logs/herbouw-$naam.log"
  fi
}

draai instructie   -m src.data.bouw_instructie --qa 60000 --samenvatten 40000
draai vragen       -m src.data.bouw_vragen --open 40000 --geenkennis 12000 --onthouding 6000
draai wikifeiten   -m src.data.bouw_wikifeiten --doel 80000
draai meerkeuze    -m src.data.bouw_meerkeuze --doel 60000
draai grammatica   -m src.data.bouw_grammatica --doel 50000
draai sommen       -m src.data.bouw_sommen --doel 60000
draai vaardigheden -m src.data.bouw_vaardigheden
draai tldr         -m src.data.bouw_tldr
echo "=== alle delen langs geweest ==="
