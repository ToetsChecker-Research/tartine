"""Zet een Boterham-checkpoint om naar HuggingFace-formaat, als Qwen3.

Waarom dit bestaat
------------------
EuroEval leest HuggingFace-modellen en niets anders. Zonder deze stap is er dus
geen enkele EuroEval-score, en zonder EuroEval-score is de hele weddenschap uit
de EuroEval-scores onmeetbaar. Dit is het kortste pad tussen "we hebben een checkpoint" en
"we weten waar we staan".

Waarom Qwen3 en niet eigen modelcode
------------------------------------
`src/model.py` is regel voor regel een Qwen3. Dat is niet toevallig zo gegroeid
maar zo gebouwd, en het is hier de opbrengst: er hoeft geen `modeling_*.py` mee,
er is geen `trust_remote_code` nodig, en elk stuk gereedschap dat Qwen3 aankan
werkt meteen. Punt voor punt nagelopen op 18-08-2026:

| onderdeel | Boterham | Qwen3 |
|---|---|---|
| normalisatie | RMSNorm, in fp32 gerekend | idem |
| attentie | GQA, `q/k/v/o_proj` zonder bias | idem |
| QK-norm | RMSNorm over `head_dim`, ná het splitsen in koppen en vóór RoPE | idem |
| RoPE | `cat((freqs, freqs))` met `rotate_half` | idem (de HF-conventie, niet de GPT-NeoX-variant) |
| mlp | SwiGLU: `down(silu(gate(x)) * up(x))` | idem |
| residu | pre-norm, twee takken per blok | idem |
| embeddings | gedeeld met `lm_head` | idem, via `tie_word_embeddings` |

Die derde en vierde regel zijn de gevaarlijke. Zou de QK-norm ná RoPE staan, of
zou RoPE de twee helften afwisselen in plaats van te splitsen, dan laadt het
model probleemloos en produceert het onzin. Daarom controleert `--controleer`
niet de vorm van de tensors maar de logits: hetzelfde stukje tekst door beide
modellen, en dan het verschil.

De naamsomzetting zelf is triviaal en dat hoort ook zo: alles behalve `lm_head`
krijgt er `model.` voor.

Gebruik
-------
    python -m src.evaluation.export_hf runs/boterham-lite-sft/beste.pt
    python -m src.evaluation.export_hf runs/.../beste.pt --uit export/boterham-lite
    python -m src.evaluation.export_hf --zelftest    # zonder checkpoint

Daarna, met de venv van EuroEval:

    .venv-euroeval/Scripts/euroeval --model export/boterham-lite \\
        --dataset mmlu-nl --dataset scala-nl --dataset squad-nl \\
        --dataset wiki-lingua-nl
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.prompt import (ASSISTENT, DENKEN, EINDE, EINDE_DENKEN,  # noqa: E402
                        GEBRUIKER, SYSTEEM)

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "tokenizer" / "boterham.json"


# --------------------------------------------------------------------------
# Gewichten
# --------------------------------------------------------------------------

def hernoem(staat: dict, tie: bool) -> dict:
    """Boterham-sleutels naar Qwen3-sleutels.

    Alles wat bij het transformerlichaam hoort krijgt `model.` ervoor; alleen
    `lm_head` staat bij Qwen3 op het hoogste niveau. Verder is er niets te
    hernoemen, want de modules heten in `src/model.py` al zoals ze bij Qwen3
    heten.

    De rotary-buffers gaan er niet in: `cos_cached` en `sin_cached` zijn
    `persistent=False` en worden door Qwen3 zelf berekend uit `rope_theta`.
    Zouden ze er wel in staan, dan klaagt `from_pretrained` over onverwachte
    sleutels.
    """
    uit: dict[str, torch.Tensor] = {}
    overgeslagen: list[str] = []
    for sleutel, waarde in staat.items():
        if "rotary" in sleutel or sleutel.endswith(("cos_cached", "sin_cached")):
            overgeslagen.append(sleutel)
            continue
        if sleutel.startswith("lm_head."):
            uit[sleutel] = waarde
        else:
            uit[f"model.{sleutel}"] = waarde

    # Bij gedeelde embeddings verwacht HF alléén `model.embed_tokens.weight`.
    # Beide opschrijven zou de tensor verdubbelen in het bestand en bij het
    # laden een waarschuwing geven over een sleutel die al gebonden is.
    if tie:
        uit.pop("lm_head.weight", None)

    if overgeslagen:
        print(f"  overgeslagen buffers: {', '.join(overgeslagen[:3])}"
              f"{' ...' if len(overgeslagen) > 3 else ''}")
    return uit


def hf_config(cfg: BoterhamConfig, tok_grootte: int, eos_id: int | None,
              bos_id: int | None, pad_id: int | None) -> dict:
    """De `config.json` die Qwen3ForCausalLM verwacht.

    `head_dim` staat er expliciet in. Qwen3 laat toe dat die losstaat van
    `hidden_size / num_attention_heads`, en wat het model doet moet in het
    bestand staan en niet uit een deling volgen die morgen anders kan zijn.
    """
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "hidden_size": cfg.hidden_size,
        "initializer_range": cfg.initializer_range,
        "intermediate_size": cfg.intermediate_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "max_window_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_key_value_heads": cfg.num_key_value_heads,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_scaling": None,
        "rope_theta": cfg.rope_theta,
        "sliding_window": None,
        "use_sliding_window": False,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "torch_dtype": "float32",
        "use_cache": True,
        # Het vocabulaire van de tokenizer is leidend en niet dat van de config.
        # Ze horen gelijk te zijn; zijn ze dat niet, dan is er iets grondig mis
        # en dat wordt bij het exporteren gemeld in plaats van hier verstopt.
        "vocab_size": tok_grootte,
    }


# Het chatsjabloon in Jinja, zodat `apply_chat_template` hetzelfde formaat
# oplevert als `src/prompt.py`. Zonder dit moet elk stuk gereedschap dat met dit
# model praat het formaat raden, en een model dat op één formaat is gefinetuned
# en op een ander wordt bevraagd meet niets. Zie de kop van src/prompt.py.
#
# `add_generation_prompt` opent de modelbeurt en laat hem open; het model
# schrijft dan zelf verder, eventueel eerst een blok tussen de denktokens.
CHATSJABLOON = (
    "{% for bericht in messages %}"
    "{% if bericht['role'] == 'system' %}"
    f"{SYSTEEM}{{{{ '\\n' + bericht['content'] + '\\n' }}}}"
    "{% elif bericht['role'] == 'user' %}"
    f"{GEBRUIKER}{{{{ '\\n' + bericht['content'] + '\\n' }}}}"
    "{% else %}"
    f"{ASSISTENT}{{{{ '\\n' + bericht['content'] }}}}{EINDE}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    f"{ASSISTENT}{{{{ '\\n' }}}}"
    "{% endif %}"
)


def schrijf_tokenizer(bron: Path, doel: Path) -> None:
    """Kopieert de tokenizer, met één wijziging: geen `</s>` meer achter elke tekst.

    De tokenizer heeft een post-processor die om elke encode `<s> ... </s>` zet.
    Dat is precies goed voor pretraining, want daar markeert het de grenzen van
    een document. Voor een instructiemodel is het fout: EuroEval codeert een
    prompt en krijgt er dan een documenteinde achteraan, vlak vóór de plek waar
    het model moet antwoorden. Dat token heeft het model daar nog nooit gezien.

    `finetune.py` omzeilt dit met `add_special_tokens=False` en zet zelf
    `[bos] + prompt + antwoord` in elkaar. Wie het model via HuggingFace laadt
    kan dat niet weten, dus de export moet zich gedragen zoals de training:
    alleen `<s>` vooraan.

    Zonder deze stap laadt alles en meet je een model dat een token te veel
    krijgt. Weer zo'n fout die niets kapotmaakt en alleen de score verlaagt.
    """
    tok = json.loads(bron.read_text(encoding="utf-8"))
    bos_id = None
    for stuk in tok.get("added_tokens", []):
        if stuk.get("content") == "<s>":
            bos_id = stuk["id"]
            break
    if bos_id is None:
        print("  LET OP: geen <s> in de tokenizer; post-processor onaangeroerd.")
    else:
        tok["post_processor"] = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [bos_id], "tokens": ["<s>"]},
            },
        }
        print("  post-processor aangepast: alleen <s> vooraan, geen </s> erachter")
    doel.write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")


def tokenizer_config(eos: str, bos: str, pad: str, unk: str) -> dict:
    return {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 2048,
        "bos_token": bos,
        "eos_token": eos,
        "pad_token": pad,
        "unk_token": unk,
        "clean_up_tokenization_spaces": False,
        # Bij het meten wil je de denktokens zien en niet stilzwijgend kwijt
        # zijn; decode() gooit speciale tokens anders standaard weg.
        "additional_special_tokens": [GEBRUIKER, ASSISTENT, SYSTEEM, EINDE,
                                      DENKEN, EINDE_DENKEN],
        "chat_template": CHATSJABLOON,
    }


# --------------------------------------------------------------------------
# Exporteren
# --------------------------------------------------------------------------

def exporteer(checkpoint: Path, uit_dir: Path,
              tokenizer_pad: Path | None = None) -> Path:
    tokenizer_pad = tokenizer_pad or TOKENIZER
    if not tokenizer_pad.exists():
        raise SystemExit(f"Tokenizer niet gevonden: {tokenizer_pad}")

    print(f"Laden: {checkpoint}")
    # map_location="cpu" en niets anders: deze stap hoort naast een lopende
    # training te kunnen draaien zonder een byte VRAM te vragen.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = BoterhamConfig(**ck["model_config"])
    staat = ck["model"]
    print(f"  {cfg.name} | stap {ck.get('stap', 0):,} | "
          f"val-loss {ck.get('val_loss', float('nan')):.4f}"
          f"{' | gefinetuned' if ck.get('sft') else ''}")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_pad))
    tok_grootte = tok.get_vocab_size()
    if tok_grootte != cfg.vocab_size:
        raise SystemExit(
            f"Het vocabulaire van de tokenizer ({tok_grootte:,}) en dat van het "
            f"model ({cfg.vocab_size:,}) verschillen. Dat betekent dat dit "
            f"checkpoint bij een andere tokenizer hoort, en dan is elke "
            f"token-id verschoven. Exporteren zou een model opleveren dat "
            f"vloeiende onzin schrijft.")

    # Qwen3 heeft QK-norm altijd aan en kent er geen knop voor. Een Boterham met
    # qk_norm=False mist dus `q_norm`/`k_norm` in de gewichten, waarna HF ze
    # zelf op één zet en alsnog gaat normaliseren. Er gaat niets stuk en er komt
    # geen waarschuwing: het model laadt en is een ánder model.
    #
    # Gemeten 18-08-2026 met de zelftest: grootste verschil in de logits 1,3e+00
    # en 56,2% dezelfde voorspelling. Dat is niet "iets afwijkend", dat is een
    # ander model. Vandaar afbreken en niet waarschuwen.
    if not cfg.qk_norm:
        raise SystemExit(
            "Dit checkpoint is getraind met qk_norm=False, en Qwen3 heeft de "
            "QK-norm altijd aan. De export zou laden en onzin geven (gemeten: "
            "56% dezelfde voorspelling). Train met qk_norm=True, of schrijf een "
            "eigen modeling-bestand mee.")

    uit_dir.mkdir(parents=True, exist_ok=True)
    nieuw = hernoem(staat, cfg.tie_word_embeddings)

    eos_id = ck.get("eos_token_id") or tok.token_to_id(EINDE) or tok.token_to_id("</s>")
    bos_id = tok.token_to_id("<s>")
    pad_id = tok.token_to_id("<pad>")

    conf = hf_config(cfg, tok_grootte, eos_id, bos_id, pad_id)
    (uit_dir / "config.json").write_text(json.dumps(conf, indent=2) + "\n",
                                         encoding="utf-8")
    (uit_dir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": bos_id, "eos_token_id": eos_id, "pad_token_id": pad_id,
        "do_sample": False, "max_new_tokens": 256,
    }, indent=2) + "\n", encoding="utf-8")

    schrijf_tokenizer(tokenizer_pad, uit_dir / "tokenizer.json")
    (uit_dir / "tokenizer_config.json").write_text(json.dumps(
        tokenizer_config(EINDE, "<s>", "<pad>", "<unk>"),
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (uit_dir / "special_tokens_map.json").write_text(json.dumps({
        "bos_token": "<s>", "eos_token": EINDE, "pad_token": "<pad>",
        "unk_token": "<unk>",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in nieuw.items()},
                  str(uit_dir / "model.safetensors"),
                  metadata={"format": "pt"})
        bestand = "model.safetensors"
    except ImportError:
        torch.save(nieuw, uit_dir / "pytorch_model.bin")
        bestand = "pytorch_model.bin"

    n_par = sum(v.numel() for v in nieuw.values())
    print(f"  {len(nieuw)} tensors, {n_par/1e6:.1f}M parameters -> {bestand}")
    print(f"  geschreven naar {uit_dir}")
    return uit_dir


# --------------------------------------------------------------------------
# Controle
# --------------------------------------------------------------------------

def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    """De logits uit een Boterham-forward.

    `BoterhamForCausalLM.forward` geeft een dict terug (`logits`, `kv_caches`),
    en zonder labels zitten de logits daar wél in. Met labels niet: dan geeft
    hij alleen de loss terug, want het materialiseren van een tensor van
    [tokens, 32.000] als graafuitvoer kostte 262 MB (gemeten 17-08-2026).
    """
    uit = model(ids)
    return uit["logits"] if isinstance(uit, dict) else uit[0]


def controleer(checkpoint: Path, uit_dir: Path, tokenizer_pad: Path | None = None,
               tekst: str = "De rechtbank overweegt dat het beroep gegrond is.") -> bool:
    """Vergelijkt de logits van het origineel met die van de export.

    Dit is de enige controle die iets bewijst. Een vergelijking van tensorvormen
    zegt niets: bij een verkeerde RoPE-conventie of een QK-norm op de verkeerde
    plek klopt elke vorm en is elke uitkomst fout. Alleen de getallen aan het
    eind van de keten vangen dat.
    """
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = Tokenizer.from_file(str(tokenizer_pad or TOKENIZER))
    ids = torch.tensor([tok.encode(tekst, add_special_tokens=False).ids])

    # Eerst de tokenizer, want die fout is stiller dan de gewichtenfout. Levert
    # de export andere token-id's dan de training, dan klopt elk gewicht en meet
    # je alsnog iets anders. Vergeleken wordt met wat finetune.py doet:
    # [bos] + de tokens, en geen documenteinde erachter.
    from src.prompt import prompt as chatprompt
    proef = chatprompt("Wat is de hoofdstad van Portugal?")
    training = [tok.token_to_id("<s>")] + tok.encode(proef, add_special_tokens=False).ids
    via_hf = AutoTokenizer.from_pretrained(str(uit_dir))(proef).input_ids
    if training != via_hf:
        print(f"\n  LET OP: de tokenizer van de export geeft andere id's dan de "
              f"training.\n    training: {training[:12]}\n    export  : {via_hf[:12]}")
        return False
    print(f"  tokenizer geeft dezelfde id's als de training ({len(training)} tokens)")

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    eigen = BoterhamForCausalLM(BoterhamConfig(**ck["model_config"]))
    eigen.load_state_dict(ck["model"])
    eigen.eval()

    hf = AutoModelForCausalLM.from_pretrained(str(uit_dir), dtype=torch.float32)
    hf.eval()

    with torch.no_grad():
        a = _logits(eigen, ids)
        b = hf(ids).logits

    verschil = (a - b).abs().max().item()
    schaal = a.abs().max().item()
    gelijk_top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"\n  grootste verschil in de logits : {verschil:.3e}")
    print(f"  ten opzichte van de schaal     : {verschil/max(schaal, 1e-9):.3e}")
    print(f"  zelfde voorspelling per positie: {100*gelijk_top1:.1f}%")

    goed = verschil < 1e-3 and gelijk_top1 > 0.999
    print("  " + ("de export klopt." if goed else
                  "LET OP: de export wijkt af. Niet gebruiken voor een meting."))
    return goed


def zelftest() -> bool:
    """Exporteert een klein, willekeurig model en controleert het.

    Zo is de omzetting te testen zonder een checkpoint aan te raken, en dus ook
    naast een lopende training: geen GPU, geen `data/bin`, geen bestand dat op
    dat moment wordt weggeschreven.
    """
    import tempfile
    print("Zelftest: klein willekeurig model, geen checkpoint nodig.\n")
    cfg = BoterhamConfig(vocab_size=512, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128)
    model = BoterhamForCausalLM(cfg)
    model.eval()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ck_pad = tmp / "proef.pt"
        torch.save({"model": model.state_dict(), "model_config": cfg.__dict__,
                    "stap": 0, "val_loss": float("nan")}, ck_pad)

        # Een tokenizer van 512 stuks, alleen om de vocabulairecontrole te laten
        # slagen. De export raakt de inhoud niet aan.
        from tokenizers import Tokenizer, models
        t = Tokenizer(models.BPE())
        t.add_tokens([f"t{i}" for i in range(512)])
        tok_pad = tmp / "tok.json"
        t.save(str(tok_pad))

        uit = tmp / "hf"
        exporteer(ck_pad, uit, tokenizer_pad=tok_pad)

        ids = torch.randint(0, 512, (1, 16))
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(str(uit), dtype=torch.float32)
        hf.eval()
        with torch.no_grad():
            a = _logits(model, ids)
            b = hf(ids).logits
        verschil = (a - b).abs().max().item()
        top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        print(f"\n  grootste verschil in de logits : {verschil:.3e}")
        print(f"  zelfde voorspelling per positie: {100*top1:.1f}%")
        goed = verschil < 1e-3 and top1 > 0.999
        print("  " + ("de omzetting klopt." if goed else "LET OP: de omzetting wijkt af."))
        return goed


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Boterham naar HuggingFace (Qwen3)")
    p.add_argument("checkpoint", nargs="?", default=None)
    p.add_argument("--uit", default=None, help="doelmap (standaard export/<naam>)")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--controleer", action="store_true",
                   help="logits van origineel en export vergelijken")
    p.add_argument("--zelftest", action="store_true",
                   help="omzetting testen op een klein willekeurig model")
    a = p.parse_args()

    if a.zelftest:
        raise SystemExit(0 if zelftest() else 1)
    if not a.checkpoint:
        p.error("geef een checkpoint op, of gebruik --zelftest")

    ck_pad = Path(a.checkpoint)
    uit = Path(a.uit) if a.uit else ROOT / "export" / ck_pad.parent.name
    tok_pad = Path(a.tokenizer) if a.tokenizer else None
    exporteer(ck_pad, uit, tok_pad)
    if a.controleer:
        raise SystemExit(0 if controleer(ck_pad, uit, tok_pad) else 1)
