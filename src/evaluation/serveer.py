"""Een OpenAI-compatibele server voor een geëxporteerd Boterham-model.

Waarom dit bestaat
------------------
EuroEval 18 kent voor generatieve modellen nog maar twee wegen: vLLM, en een
API die op OpenAI lijkt (het LiteLLM-pad). Het transformers-pad dat er vroeger
was is eruit gesloopt:

    model_loading.py
      case (GENERATIVE, VLLM,     False): VLLMModel
      case (ENCODER,    TRANSFORMERS, False): HuggingFaceEncoderModel
      case (GENERATIVE, LITELLM,  False): LiteLLMModel

vLLM heeft geen wheels voor Windows, en de vLLM-tak eist bovendien `nvcc` op
het pad. Dat betekent: of een Linux-machine, of zelf de API leveren waar
EuroEval om vraagt. Dit bestand is die tweede weg. Het model draait gewoon op
de 4060 via transformers, en EuroEval praat ertegen met

    euroeval --model openai/boterham --api-base http://127.0.0.1:8123/v1

Wat EuroEval hier echt nodig heeft
----------------------------------
Meer dan tekst teruggeven, en dat is de reden dat dit geen tien regels is:

1. **top-logprobs per gegenereerd token.** Bij de classificatietaken (ScaLA-nl
   en MMLU-nl) kiest EuroEval het label niet uit de tekst maar uit de
   waarschijnlijkheden van het eerste token; zie
   `task_group_utils/sequence_classification.py`. Zonder logprobs valt het
   terug op tekstvergelijking met woord-edit-afstand, en dan meet je hoe netjes
   het model formatteert in plaats van wat het weet. Met logprobs meet dit pad
   hetzelfde als de vLLM-tak van EuroEval doet.

2. **Bundelen.** EuroEval stuurt tot 20 verzoeken tegelijk en doet tien
   iteraties over de testset, elk met andere few-shot-voorbeelden, dus er is
   geen cache-winst: reken op tienduizenden generaties per dataset. Eén voor
   één afhandelen is uren; een werkdraad die binnenkomende verzoeken tot een
   batch verzamelt maakt er minuten van.

3. **Links afkappen.** De contextlengte van boterham-lite is 2048 tokens. Een
   few-shot-prompt die daaroverheen gaat moet worden ingekort en niet
   stilzwijgend de aandacht laten ontsporen. Dat gebeurt hier, en het wordt
   geteld, zodat het in de uitslag terug te vinden is.

Wat dit *niet* doet: `response_format` afdwingen. EuroEval vraagt bij de
classificatietaken om JSON (`{"label": [...]}`) omdat API-modellen dat kunnen.
Boterham-lite kan dat niet, en het hoeft ook niet: het antwoord komt uit de
logprobs, en EuroEval valt netjes terug als de tekst geen JSON is
(`_create_model_output` vangt de `JSONDecodeError`). Het veld wordt daarom
geaccepteerd en genegeerd. Dat is een bewuste afwijking van de OpenAI-API.

Gebruik
-------
    .venv-euroeval/Scripts/python.exe -m src.evaluation.serveer export/sft-v2-alles
    .venv-euroeval/Scripts/python.exe -m src.evaluation.serveer export/... --poort 8123

Draait even goed in de gewone omgeving; er wordt niets uit `src/` geïmporteerd,
alleen torch en transformers.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Los van src/prompt.py, want dit bestand moet ook in de venv van EuroEval
# draaien en daar staat de repo niet op het pad.
DENKEN = "<|denken|>"
EINDE_DENKEN = "<|einde_denken|>"


class Motor:
    """Het model, met één werkdraad die verzoeken tot batches samenvoegt."""

    def __init__(self, pad: Path, apparaat: str, dtype: torch.dtype,
                 max_batch: int, wachttijd_ms: float, max_context: int,
                 denken_apart: bool = False, min_antwoord: int = 256) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(pad))
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(str(pad), dtype=dtype)
        self.model.to(apparaat)
        self.model.eval()

        self.apparaat = apparaat
        self.max_batch = max_batch
        self.wachttijd = wachttijd_ms / 1000.0
        self.max_context = max_context
        self.denken_apart = denken_apart
        self.min_antwoord = min_antwoord

        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.eos_id = self.tokenizer.eos_token_id

        self.rij: queue.SimpleQueue = queue.SimpleQueue()
        self.telling = {"verzoeken": 0, "batches": 0, "tokens": 0, "afgekapt": 0}
        threading.Thread(target=self._lus, daemon=True).start()

    # -- kant van het verzoek -------------------------------------------

    def vraag(self, ids: list[int], max_nieuw: int, wil_logprobs: bool,
              top_k: int, stops: list[str]) -> dict:
        """Zet een verzoek in de rij en wacht op het antwoord."""
        # Afkappen aan de linkerkant: het eind van de prompt is de vraag zelf,
        # en dat is het laatste wat je wilt weggooien. Er blijft altijd ruimte
        # voor `min_antwoord` tokens antwoord over; vraagt de client om meer
        # dan er daarna nog past (EuroEval vraagt bij redeneermodellen om
        # 8.192), dan krijgt hij wat er in het venster van 2.048 past en niet
        # een prompt van één token.
        ruimte = self.max_context - min(max_nieuw, self.min_antwoord)
        if len(ids) > ruimte:
            ids = ids[-ruimte:]
            self.telling["afgekapt"] += 1
        max_nieuw = max(1, min(max_nieuw, self.max_context - len(ids)))

        taak = {
            "ids": ids, "max_nieuw": max_nieuw, "logprobs": wil_logprobs,
            "top_k": top_k, "stops": stops,
            "klaar": threading.Event(), "uit": None,
        }
        self.rij.put(taak)
        taak["klaar"].wait()
        if isinstance(taak["uit"], Exception):
            raise taak["uit"]
        return taak["uit"]

    # -- kant van het model ---------------------------------------------

    def _lus(self) -> None:
        while True:
            taak = self.rij.get()
            groep = [taak]
            # Even wachten of er meer aankomt. De sleutel is (aantal tokens,
            # logprobs ja/nee): verzoeken met een andere generatielengte in
            # dezelfde batch stoppen betekent dat de korte op de lange wachten.
            sleutel = (taak["max_nieuw"], taak["logprobs"], taak["top_k"])
            einde = time.monotonic() + self.wachttijd
            rest: list[dict] = []
            while len(groep) < self.max_batch:
                over = einde - time.monotonic()
                if over <= 0:
                    break
                try:
                    volgende = self.rij.get(timeout=over)
                except queue.Empty:
                    break
                if (volgende["max_nieuw"], volgende["logprobs"],
                        volgende["top_k"]) == sleutel:
                    groep.append(volgende)
                else:
                    rest.append(volgende)
            for achtergebleven in rest:
                self.rij.put(achtergebleven)

            try:
                self._draai(groep)
            except Exception as fout:  # noqa: BLE001 - moet altijd door
                for t in groep:
                    t["uit"] = fout
                    t["klaar"].set()

    @torch.inference_mode()
    def _draai(self, groep: list[dict]) -> None:
        max_nieuw = groep[0]["max_nieuw"]
        wil_logprobs = groep[0]["logprobs"]
        top_k = groep[0]["top_k"]

        breedte = max(len(t["ids"]) for t in groep)
        invoer = torch.full((len(groep), breedte), self.pad_id, dtype=torch.long)
        masker = torch.zeros((len(groep), breedte), dtype=torch.long)
        for i, t in enumerate(groep):
            n = len(t["ids"])
            invoer[i, breedte - n:] = torch.tensor(t["ids"], dtype=torch.long)
            masker[i, breedte - n:] = 1
        invoer = invoer.to(self.apparaat)
        masker = masker.to(self.apparaat)

        uit = self.model.generate(
            input_ids=invoer, attention_mask=masker,
            max_new_tokens=max_nieuw, do_sample=False,
            pad_token_id=self.pad_id, eos_token_id=self.eos_id,
            return_dict_in_generate=True, output_logits=wil_logprobs,
        )
        nieuw = uit.sequences[:, breedte:]

        # De logits per stap, pas op het laatst naar log-kansen. `output_logits`
        # geeft de ruwe logits; bij greedy decoding is er geen processor die er
        # nog iets aan verandert, dus dit is precies de verdeling van het model.
        logkansen = None
        if wil_logprobs and getattr(uit, "logits", None):
            logkansen = [torch.log_softmax(stap.float(), dim=-1)
                         for stap in uit.logits]

        self.telling["batches"] += 1
        self.telling["verzoeken"] += len(groep)

        for i, taak in enumerate(groep):
            rij_ids = nieuw[i].tolist()
            # Alles vanaf het eerste eindetoken hoort niet bij het antwoord.
            if self.eos_id is not None and self.eos_id in rij_ids:
                lengte = rij_ids.index(self.eos_id)
                reden = "stop"
            else:
                lengte = len(rij_ids)
                reden = "length"
            gebruikt = rij_ids[:lengte]
            tekst = self.tokenizer.decode(gebruikt, skip_special_tokens=True)

            # Eerst het denkblok eraf, dan pas de stopwoorden. Die volgorde was
            # omgekeerd en dat kostte antwoorden: het denkblok begint met een
            # regelovergang, dus een stopwoord als "\n" knipte de uitvoer af
            # vóórdat het antwoord er was en de client kreeg een lege string.
            # Op SQuAD-nl was 7,5% van de uitvoer leeg (97 van 1.296).
            #
            # Ook niet meer achter `--denken-apart`. Die vlag hoort te bepalen
            # of de redenering wordt terúggegeven, niet of hij uit het antwoord
            # gehaald wordt; dat laatste moet altijd, anders leest de client
            # "Even nagaan of het er staat" als het antwoord.
            denken = None
            if DENKEN in tekst or EINDE_DENKEN in tekst:
                kop, gesloten, staart = tekst.partition(EINDE_DENKEN)
                denken = kop.replace(DENKEN, "").strip()
                # Geen sluittoken: het model dacht nog toen het budget op was.
                # Dan is er geen antwoord, en dat is iets anders dan een leeg
                # antwoord; `reden` zegt welke van de twee.
                tekst = staart.strip() if gesloten else ""
                if not gesloten:
                    reden = "length"

            # Een antwoord dat met witruimte begint verliest anders alles bij
            # het eerste stopwoord.
            tekst = tekst.lstrip()
            for stopwoord in taak["stops"]:
                if stopwoord and stopwoord in tekst:
                    tekst = tekst.split(stopwoord)[0]
                    reden = "stop"

            inhoud = None
            if logkansen is not None:
                inhoud = []
                for stap, token_id in enumerate(gebruikt):
                    verdeling = logkansen[stap][i]
                    waarden, indices = torch.topk(verdeling, top_k)
                    inhoud.append({
                        "token": self.tokenizer.decode([token_id]),
                        "logprob": float(verdeling[token_id]),
                        "bytes": None,
                        "top_logprobs": [
                            {"token": self.tokenizer.decode([int(idx)]),
                             "logprob": float(waarde), "bytes": None}
                            for waarde, idx in zip(waarden.tolist(), indices.tolist())
                        ],
                    })

            self.telling["tokens"] += len(gebruikt)
            taak["uit"] = {
                # De redenering gaat alleen mee als de client erom vroeg; hij
                # wordt hierboven altijd afgesplitst, ook zonder die vlag.
                "tekst": tekst, "reden": reden,
                "denken": denken if self.denken_apart else None,
                "prompt_tokens": len(taak["ids"]),
                "completion_tokens": len(gebruikt),
                "logprobs": {"content": inhoud} if inhoud is not None else None,
            }
            taak["klaar"].set()

    # -- prompt -----------------------------------------------------------

    def ids_van_berichten(self, berichten: list[dict]) -> list[int]:
        tekst = self.tokenizer.apply_chat_template(
            berichten, tokenize=False, add_generation_prompt=True)
        # Met `add_special_tokens=True` zet de post-processor van de export er
        # `<s>` voor, precies zoals finetune.py dat deed. Zie export_hf.py.
        return self.tokenizer(tekst, add_special_tokens=True).input_ids

    def ids_van_tekst(self, tekst: str) -> list[int]:
        return self.tokenizer(tekst, add_special_tokens=True).input_ids


def antwoord_van(motor: Motor, uit: dict, model_naam: str, chat: bool) -> dict:
    keuze: dict = {"index": 0, "finish_reason": uit["reden"],
                   "logprobs": uit["logprobs"]}
    if chat:
        keuze["message"] = {"role": "assistant", "content": uit["tekst"]}
        if uit.get("denken"):
            keuze["message"]["reasoning_content"] = uit["denken"]
    else:
        keuze["text"] = uit["tekst"]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion" if chat else "text_completion",
        "created": int(time.time()),
        "model": model_naam,
        "choices": [keuze],
        "usage": {
            "prompt_tokens": uit["prompt_tokens"],
            "completion_tokens": uit["completion_tokens"],
            "total_tokens": uit["prompt_tokens"] + uit["completion_tokens"],
        },
    }


def maak_handler(motor: Motor, model_naam: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:  # geen regel per verzoek
            pass

        def _stuur(self, code: int, lichaam: dict) -> None:
            rauw = json.dumps(lichaam).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(rauw)))
            self.end_headers()
            self.wfile.write(rauw)

        def do_GET(self) -> None:  # noqa: N802 - naam ligt vast
            if self.path.rstrip("/").endswith("/models"):
                self._stuur(200, {"object": "list", "data": [
                    {"id": model_naam, "object": "model", "owned_by": "boterham"}]})
            else:
                self._stuur(404, {"error": {"message": "niet gevonden"}})

        def do_POST(self) -> None:  # noqa: N802 - naam ligt vast
            lengte = int(self.headers.get("Content-Length", 0))
            try:
                verzoek = json.loads(self.rfile.read(lengte) or b"{}")
            except json.JSONDecodeError as fout:
                self._stuur(400, {"error": {"message": f"geen geldige JSON: {fout}"}})
                return

            chat = "chat" in self.path
            # EuroEval stuurt `max_completion_tokens`; oudere clients `max_tokens`.
            max_nieuw = int(verzoek.get("max_completion_tokens")
                            or verzoek.get("max_tokens") or 256)
            max_nieuw = max(1, min(max_nieuw, motor.max_context - 1))
            wil_logprobs = bool(verzoek.get("logprobs"))
            top_k = int(verzoek.get("top_logprobs") or 5)
            top_k = max(1, min(top_k, 20))
            stops = verzoek.get("stop") or []
            if isinstance(stops, str):
                stops = [stops]

            try:
                if chat:
                    berichten = verzoek.get("messages") or []
                    ids = motor.ids_van_berichten(berichten)
                else:
                    ids = motor.ids_van_tekst(verzoek.get("prompt") or "")
                uit = motor.vraag(ids, max_nieuw, wil_logprobs, top_k, stops)
            except Exception as fout:  # noqa: BLE001 - naar de client, niet omvallen
                self._stuur(500, {"error": {"message": str(fout),
                                            "type": "server_error"}})
                return

            self._stuur(200, antwoord_van(motor, uit, model_naam, chat))

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="OpenAI-API voor een Boterham-export")
    p.add_argument("model", help="map met de HuggingFace-export")
    p.add_argument("--poort", type=int, default=8123)
    p.add_argument("--naam", default="boterham",
                   help="modelnaam die de API teruggeeft")
    p.add_argument("--apparaat", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--wachttijd-ms", type=float, default=20.0,
                   help="hoe lang op meer verzoeken wachten voor een batch")
    p.add_argument("--max-context", type=int, default=2048)
    p.add_argument("--min-antwoord", type=int, default=256,
                   help="hoeveel tokens antwoord er minimaal overblijft na afkappen")
    p.add_argument("--denken-apart", action="store_true",
                   help="het denkblok als `reasoning_content` teruggeven in "
                        "plaats van als antwoord")
    a = p.parse_args()

    motor = Motor(Path(a.model), a.apparaat,
                  getattr(torch, a.dtype), a.max_batch, a.wachttijd_ms,
                  a.max_context, a.denken_apart, a.min_antwoord)
    print(f"model geladen: {a.model} op {a.apparaat} ({a.dtype}), "
          f"context {a.max_context}, batch tot {a.max_batch}"
          f"{', denkblok apart' if a.denken_apart else ''}")

    server = ThreadingHTTPServer(("127.0.0.1", a.poort),
                                 maak_handler(motor, a.naam))
    server.daemon_threads = True
    print(f"luistert op http://127.0.0.1:{a.poort}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\n{motor.telling['verzoeken']:,} verzoeken in "
              f"{motor.telling['batches']:,} batches, "
              f"{motor.telling['tokens']:,} tokens gegenereerd, "
              f"{motor.telling['afgekapt']:,} prompts afgekapt")


if __name__ == "__main__":
    main()
