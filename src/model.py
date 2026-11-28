"""
Boterham — een Nederlandse decoder-only transformer.

Architectuur: Llama-achtig (pre-norm RMSNorm, GQA, RoPE, SwiGLU) met drie
afwijkingen die op kleine schaal en met weinig compute meetbaar helpen:

  1. QK-norm      : RMSNorm op queries en keys voor de attention. Houdt de
                    logits begrensd zodat we een agressievere learning rate
                    kunnen rijden zonder loss-spikes.
  2. tied embeds  : embed_tokens en lm_head delen gewichten. Bij vocab 32k en
                    hidden 768 scheelt dat 25% van alle parameters.
  3. z-loss       : kleine straf op log(sum(exp(logits))). Voorkomt dat de
                    logits wegdrijven in bf16.

Alles draait via F.scaled_dot_product_attention, maar welke kernel daar
onderligt hangt af van de PyTorch-build. Zie gqa_kernel_beschikbaar().
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Hoe vaak generate() kijkt of alle reeksen op eos gestopt zijn. Elke stap
# kijken betekent een `if` op een GPU-waarde, en dus een synchronisatie per
# token: gemeten 6,9 ms van de 49,2 ms. Om de acht stappen kijken kost hooguit
# zeven tokens rekenwerk te veel, en die knipt de aanroeper er toch al af.
EOS_CHECK = 8


# --------------------------------------------------------------------------
# Configuratie
# --------------------------------------------------------------------------

@dataclass
class BoterhamConfig:
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    qk_norm: bool = True
    initializer_range: float = 0.02
    z_loss_weight: float = 1e-4
    name: str = "boterham"

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size moet deelbaar zijn door num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads moet deelbaar zijn door num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BoterhamConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# Bouwstenen
# --------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * x).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE met een vooraf berekende cos/sin-cache."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._build(max_seq_len)

    def _build(self, seq_len: int) -> None:
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(seq_len).float()
        freqs = torch.outer(t, inv_freq)          # [seq, head_dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)   # [seq, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_seq_len = seq_len

    def forward(self, seq_len: int, offset: int = 0, device=None, dtype=torch.float32):
        need = offset + seq_len
        if need > self.max_seq_len:
            self._build(need)
            self.cos_cached = self.cos_cached.to(device)
            self.sin_cached = self.sin_cached.to(device)
        cos = self.cos_cached[offset:need].to(device=device, dtype=dtype)
        sin = self.sin_cached[offset:need].to(device=device, dtype=dtype)
        return cos[None, None, :, :], sin[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def repeat_kv(t: torch.Tensor, n: int) -> torch.Tensor:
    """Herhaalt elke kv-kop n keer, zodat er net zoveel kv- als query-koppen zijn."""
    if n == 1:
        return t
    b, h, s, d = t.shape
    return t[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


_gqa_kernel: dict[tuple[int, int, int], bool] = {}


def gqa_kernel_beschikbaar(n_heads: int, n_kv_heads: int, head_dim: int) -> bool:
    """Is `enable_gqa=True` hier sneller dan K en V zelf herhalen?

    `enable_gqa=True` bespaart in theorie het kopieren van K en V. In de
    praktijk hangt het aan de PyTorch-build: een build zonder FlashAttention
    (elke +cu118-wheel) heeft alleen de memory-efficient kernel, en die eist
    evenveel kv- als query-koppen. SDPA valt dan zwijgend terug op de
    math-backend, die de volledige [b, koppen, seq, seq] scorematrix
    materialiseert en tot de backward vasthoudt.

    Gemeten op een RTX 4060 met torch 2.7.1+cu118, per laag bij micro-batch 2
    en seq 1024: enable_gqa 27,9 ms en 453 MB, repeat_kv 2,8 ms en 57 MB.

    Uitzoeken welke backend gekozen wordt is verrassend lastig: vragen of een
    backend de invoer aankan (via sdpa_kernel met een lijst) zegt alleen wat
    mogelijk is als je hem forceert, niet wat de automatische keuze doet.
    cuDNN antwoordt bijvoorbeeld 'ja' terwijl hij standaard runtime-disabled is
    en de keuze alsnog bij math uitkomt. Daarom timen we het gewoon. Dat kost
    eenmalig een halve seconde en het kan niet liegen.
    """
    sleutel = (n_heads, n_kv_heads, head_dim)
    if sleutel in _gqa_kernel:
        return _gqa_kernel[sleutel]

    n_rep = n_heads // n_kv_heads
    if not torch.cuda.is_available() or n_rep == 1:
        _gqa_kernel[sleutel] = False
        return False

    b, s = 2, 512
    q = torch.randn(b, n_heads, s, head_dim, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    k = torch.randn(b, n_kv_heads, s, head_dim, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    v = torch.randn(b, n_kv_heads, s, head_dim, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)

    def tijd(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        start, eind = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(10):
            fn()
        eind.record()
        torch.cuda.synchronize()
        return start.elapsed_time(eind)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            met = tijd(lambda: F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True).sum().backward())
            zonder = tijd(lambda: F.scaled_dot_product_attention(
                q, repeat_kv(k, n_rep), repeat_kv(v, n_rep),
                is_causal=True).sum().backward())
        # Alleen kiezen voor enable_gqa als het echt wat oplevert. Gelijkspel
        # gaat naar repeat_kv, want dat pad is op elke build hetzelfde.
        _gqa_kernel[sleutel] = met < 0.95 * zonder
    except Exception:
        _gqa_kernel[sleutel] = False

    del q, k, v
    torch.cuda.empty_cache()
    return _gqa_kernel[sleutel]


class Attention(nn.Module):
    """Grouped-query attention met RoPE, causal masking en optionele KV-cache."""

    def __init__(self, config: BoterhamConfig, rotary: RotaryEmbedding):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.rotary = rotary

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = self.k_norm = None

        # Een keer bepalen, niet per forward: dit is een constante van de build
        # en torch.compile mag hem als constante inbakken.
        self.gqa_in_kernel = gqa_kernel_beschikbaar(
            self.n_heads, self.n_kv_heads, self.head_dim)

    def forward(self, x: torch.Tensor, kv_cache=None):
        b, s, _ = x.shape

        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        cos, sin = self.rotary(s, offset=offset, device=x.device, dtype=q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        # De cache bewaart de onherhaalde kv-koppen: anders groeit hij per stap
        # met een factor n_rep mee.
        ak, av = (k, v) if self.gqa_in_kernel else (repeat_kv(k, self.n_rep),
                                                    repeat_kv(v, self.n_rep))

        # is_causal alleen als query- en key-lengte gelijk zijn. Bij decoding met
        # een cache mag het nieuwe token alle voorgaande tokens zien.
        out = F.scaled_dot_product_attention(
            q, ak, av, is_causal=(offset == 0 and s > 1),
            enable_gqa=self.gqa_in_kernel)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    def __init__(self, config: BoterhamConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: BoterhamConfig, rotary: RotaryEmbedding):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, rotary)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, kv_cache=None):
        attn_out, new_cache = self.self_attn(self.input_layernorm(x), kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class BoterhamForCausalLM(nn.Module):
    def __init__(self, config: BoterhamConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.layers = nn.ModuleList([Block(config, self.rotary) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.gradient_checkpointing = False
        self.apply(self._init_weights)

        # Residual-projecties krijgen een kleinere init zodat de variantie niet
        # met de diepte meegroeit (GPT-2 truc).
        scale = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=scale)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=scale)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    # -- introspectie -------------------------------------------------------

    def num_parameters(self, only_trainable: bool = False) -> int:
        params = self.parameters()
        if only_trainable:
            params = (p for p in params if p.requires_grad)
        seen, total = set(), 0
        for p in params:
            if id(p) not in seen:          # getiede gewichten niet dubbel tellen
                seen.add(id(p))
                total += p.numel()
        return total

    def num_non_embedding_parameters(self) -> int:
        return self.num_parameters() - self.embed_tokens.weight.numel()

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    # -- forward ------------------------------------------------------------

    def forward(self, input_ids, labels=None, kv_caches=None, ignore_index=-100):
        x = self.embed_tokens(input_ids)

        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            if self.gradient_checkpointing and self.training:
                x, c = torch.utils.checkpoint.checkpoint(layer, x, cache, use_reentrant=False)
            else:
                x, c = layer(x, cache)
            new_caches.append(c)

        x = self.norm(x)
        logits = self.lm_head(x)

        if labels is None:
            return {"logits": logits, "kv_caches": new_caches}

        # Bewust geen "logits" in de uitvoer zodra er labels zijn. Alle
        # aanroepers met labels willen alleen de loss, en zolang de logits een
        # uitvoer van de graaf zijn moet torch.compile ze materialiseren:
        # 4 x 1024 x 32000 in bf16 is 262 MB die tot na de backward blijft staan.
        return {"loss": self._verlies(logits, labels, ignore_index),
                "kv_caches": new_caches}

    def _verlies(self, logits, labels, ignore_index):
        """Cross-entropy plus z-loss, zonder de log-softmax ooit te bewaren.

        De rechttoe-rechtaan versie hiervan was
        `F.cross_entropy(flat, target)` gevolgd door `torch.logsumexp(flat)`,
        en die kost drie dingen die niet nodig zijn.

        1. Twee keer dezelfde reductie. cross_entropy rekent intern al een
           logsumexp uit; die daarna nog een keer opvragen loopt de volle
           [tokens, vocab] nog eens door. Bij micro-batch 4 is dat 131 miljoen
           waarden extra lezen, per micro-stap.
        2. De log-softmax als tensor. cross_entropy bewaart die voor de
           backward: bij micro-batch 4 een halve gigabyte die niets doet.
           Cross-entropy is z - logit[doel], dus met z in de hand is de
           log-softmax nergens voor nodig.
        3. Een `if mask.all():` op een GPU-tensor. Dat is een Python-tak op een
           waarde die pas op de GPU bekend is: torch.compile knipt de graaf
           daar in tweeen en de CPU staat er elke micro-stap op te wachten. Bij
           grad_accum 32 zijn dat 32 synchronisaties per optimizerstap, precies
           het soort wachten dat train.py in de lus zorgvuldig vermijdt.

        Wat hier staat rekent hetzelfde uit, tak-vrij en in een doorloop.
        scripts/test_verlies.py houdt dat tegen F.cross_entropy aan.
        """
        plat = logits.view(-1, logits.size(-1))
        doel = labels.reshape(-1)
        mee = doel != ignore_index
        # gather wil een geldige index, ook op plekken die we straks wegmaskeren.
        veilig = torch.where(mee, doel, torch.zeros_like(doel))

        # De cast naar fp32 zit in de reductie zelf, zodat inductor hem kan
        # invouwen en er geen fp32-kopie van de logits ontstaat. Gather doet
        # het andersom: eerst kiezen, dan casten. Dat is exact hetzelfde getal
        # en scheelt de tweede lezer van diezelfde kopie.
        z = torch.logsumexp(plat.float(), dim=-1)
        gekozen = plat.gather(1, veilig.unsqueeze(1)).squeeze(1).float()

        nul = torch.zeros((), dtype=z.dtype, device=z.device)
        n = mee.sum().clamp(min=1)
        verlies = torch.where(mee, z - gekozen, nul).sum() / n

        if self.config.z_loss_weight > 0:
            # Kleine straf op log(sum(exp(logits))), zodat de logits niet
            # wegdrijven in bf16.
            verlies = verlies + self.config.z_loss_weight * (
                torch.where(mee, z, nul).pow(2).sum() / n)
        return verlies

    # -- generatie ----------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        repetition_penalty: float = 1.1,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        caches = None
        generated = input_ids
        cur = input_ids

        # Welke tokens al gevallen zijn, als masker over het vocabulaire. De
        # eerdere versie deed per token een torch.unique() over de hele reeks
        # tot dan toe, in een Python-lus over de batch. Dat is een sortering die
        # met elke stap langer wordt, en gemeten op de 4060 kostte hij 14,7 ms
        # van de 49,2 ms per token. Bijhouden is O(1) en rekent hetzelfde uit.
        gezien = None
        if repetition_penalty != 1.0:
            gezien = torch.zeros((generated.size(0), self.config.vocab_size),
                                 dtype=torch.bool, device=generated.device)
            gezien.scatter_(1, generated, True)

        # De eos-controle stond in een `if` op een GPU-waarde, en dat is een
        # synchronisatie per token: 6,9 ms waarin de GPU niets doet. Nu loopt de
        # vlag mee op de GPU en kijken we er elke `EOS_CHECK` stappen naar. In
        # het slechtste geval staan er een paar tokens te veel achter het einde,
        # en die knipt elke aanroeper er toch al af.
        klaar = None
        if eos_token_id is not None:
            klaar = torch.zeros(generated.size(0), dtype=torch.bool,
                                device=generated.device)

        for i in range(max_new_tokens):
            out = self.forward(cur, kv_caches=caches)
            caches = out["kv_caches"]
            logits = out["logits"][:, -1, :].float()

            if gezien is not None:
                gestraft = torch.where(logits < 0, logits * repetition_penalty,
                                       logits / repetition_penalty)
                logits = torch.where(gezien, gestraft, logits)

            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p and top_p < 1.0:
                    srt, idx = logits.sort(descending=True, dim=-1)
                    cum = srt.softmax(-1).cumsum(-1)
                    drop = cum - srt.softmax(-1) > top_p
                    srt = srt.masked_fill(drop, float("-inf"))
                    logits = srt.gather(-1, idx.argsort(-1))
                next_token = torch.multinomial(logits.softmax(-1), num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            cur = next_token
            if gezien is not None:
                gezien.scatter_(1, next_token, True)

            if klaar is not None:
                klaar |= next_token.squeeze(1) == eos_token_id
                if (i + 1) % EOS_CHECK == 0 and bool(klaar.all()):
                    break

        return generated


# --------------------------------------------------------------------------
# Vooraf gedefinieerde formaten
# --------------------------------------------------------------------------

PRESETS: dict[str, dict] = {
    # ~25M niet-embedding params. Bedoeld om de pijplijn in minuten te testen.
    "tiny": dict(hidden_size=384, intermediate_size=1024, num_hidden_layers=6,
                 num_attention_heads=6, num_key_value_heads=2,
                 max_position_embeddings=1024, name="boterham-tiny"),

    # ~100M totaal. Traint volledig op de 4060 en levert echte EuroEval-scores.
    "lite": dict(hidden_size=768, intermediate_size=2048, num_hidden_layers=12,
                 num_attention_heads=12, num_key_value_heads=4,
                 max_position_embeddings=2048, name="boterham-lite"),

    # ~490M totaal. Doelmodel: lokaal aan te trainen, af te maken op een H100.
    "base": dict(hidden_size=1280, intermediate_size=3456, num_hidden_layers=26,
                 num_attention_heads=20, num_key_value_heads=4,
                 max_position_embeddings=2048, rope_theta=100000.0, name="boterham-0.5B"),

    # Voor de proef op LUMI. Breedte en diepte volgen de gangbare verhouding
    # (kopdimensie 128, SwiGLU ~8/3 x breedte afgerond op 128). Alleen met
    # --verdeling fsdp: AdamW in fp32 past bij deze groottes niet meer op een GCD.
    "1.5B": dict(hidden_size=2048, intermediate_size=5504, num_hidden_layers=32,
                 num_attention_heads=16, num_key_value_heads=4,
                 max_position_embeddings=4096, rope_theta=500000.0, name="boterham-1.5B"),
    "3B": dict(hidden_size=2560, intermediate_size=6912, num_hidden_layers=40,
               num_attention_heads=20, num_key_value_heads=4,
               max_position_embeddings=4096, rope_theta=500000.0, name="boterham-3B"),
}


def build_model(preset: str = "lite", **overrides) -> BoterhamForCausalLM:
    if preset not in PRESETS:
        raise KeyError(f"Onbekende preset '{preset}'. Keuze: {list(PRESETS)}")
    cfg = BoterhamConfig(**{**PRESETS[preset], **overrides})
    return BoterhamForCausalLM(cfg)


if __name__ == "__main__":
    for name in PRESETS:
        m = build_model(name)
        total = m.num_parameters()
        non_emb = m.num_non_embedding_parameters()
        print(f"{name:6s} {m.config.name:16s} "
              f"totaal {total/1e6:7.1f}M | zonder embeddings {non_emb/1e6:7.1f}M | "
              f"L{m.config.num_hidden_layers} d{m.config.hidden_size}")
