#!/usr/bin/env bash
# Alle metingen van één checkpoint op de gehuurde node, achter elkaar.
#
#     bash scripts/cloud/meten.sh r4-proef runs/boterham-0.5B-r4-proef/eind.pt
#     TAKEN="mmlu-nl hellaswag-nl" ZONDER_WIKILINGUA=1 bash scripts/cloud/meten.sh r3 runs/boterham-0.5B-r3/eind.pt
#
# Waarom op de node: op de laptop viel EuroEval op 08-11-2026 twee keer om op
# het ophalen van een metriek bij Hugging Face (verbinding verbroken), en de L4
# genereert sneller. De volgorde is van snel naar traag, zodat de eerste
# uitslagen er zijn terwijl de rest nog loopt.
#
# Naast een lopende training: ALLEEN_EE=1 SERVEER_BATCH=8 POORT=8124, zodat de
# server weinig geheugen pakt (op 08-11-2026: training 17,0 GB van de 23 GB).
#
# Elke modelnaam is per checkpoint uniek (boterham-<naam>), anders erft EuroEval
# de antwoorden van een ander model uit zijn cache; zie scripts/euroeval-setup.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAAM="${1:?geef een naam, bijvoorbeeld r4-proef}"
CKPT="${2:?geef het checkpoint}"
TAKEN="${TAKEN:-dbrd scala-nl mmlu-nl hellaswag-nl squad-nl conll-nl}"
MODEL="boterham-$NAAM"
source .venv/bin/activate
mkdir -p logs/meten

echo "== exporteren =="
[ -f "export/$NAAM/model.safetensors" ] || \
  python -m src.evaluation.export_hf "$CKPT" --uit "export/$NAAM" --controleer 2>&1 | tail -3

if [ -z "${ALLEEN_EE:-}" ]; then
echo "== standaardtoets, chattest, ijkset =="
python scripts/standaardtest.py --model "export/$NAAM" --naam "$NAAM" > "logs/meten/$NAAM-standaard.log" 2>&1
tail -1 "logs/meten/$NAAM-standaard.log"
python scripts/chattest.py --model "export/$NAAM" --naam "$NAAM" > "logs/meten/$NAAM-chattest.log" 2>&1
python -m src.evaluation.ijkset --model "export/$NAAM" --naam "$MODEL" > "logs/meten/$NAAM-ijkset.log" 2>&1
tail -3 "logs/meten/$NAAM-ijkset.log"
fi

echo "== EuroEval 18: $TAKEN =="
python src/evaluation/serveer.py "export/$NAAM" --naam "$MODEL" --poort "${POORT:-8123}"   --max-batch "${SERVEER_BATCH:-24}" > "logs/meten/$NAAM-serveer.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -s "http://127.0.0.1:${POORT:-8123}/v1/models" > /dev/null && break; sleep 5; done
ARGS=()
for t in $TAKEN; do ARGS+=(--dataset "$t"); done
.venv-ee18/bin/euroeval --model "openai/$MODEL" --api-base "http://127.0.0.1:${POORT:-8123}/v1" --api-key dummy \
  --max-context-length 2048 --vocabulary-size 32000 --generative-type instruction_tuned \
  "${ARGS[@]}" --evaluate-test-split > "logs/meten/$NAAM-ee18.log" 2>&1 || echo "EuroEval 18 gaf een fout, zie logs/meten/$NAAM-ee18.log"

if [ -z "${ZONDER_WIKILINGUA:-}" ]; then
  echo "== EuroEval 15.16: WikiLingua-nl, BERTScore, één herhaling =="
  mkdir -p ~/ee15
  (cd ~/ee15 && ~/boterham/.venv-ee15/bin/euroeval --model "openai/$MODEL" \
     --api-base "http://127.0.0.1:${POORT:-8123}/v1" --api-key dummy \
     --dataset wiki-lingua-nl --evaluate-test-split --num-iterations 1) \
     > "logs/meten/$NAAM-ee15.log" 2>&1 || echo "EuroEval 15.16 gaf een fout, zie logs/meten/$NAAM-ee15.log"
fi
echo "== klaar: $NAAM =="
