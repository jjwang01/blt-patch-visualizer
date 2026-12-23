import math
import torch
import tiktoken
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import BltPatcher, BltPatcherConfig


app = FastAPI(title="BLT Patch & Entropy Visualizer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_meta_blt_entropy(repo_id: str = "facebook/blt-entropy") -> BltPatcher:
    """Downloads Meta's raw blt-entropy weights and maps keys to Hugging Face BltPatcher."""
    print(f"Downloading & converting {repo_id} weights...")
    weights_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
    raw_state = load_file(weights_path)

    # Remap Meta's original Llama-style parameter names to HF transformers names
    key_map = {
        "tok_embeddings.weight": "embed_tokens.weight",
        "norm.weight": "norm.weight",
        "output.weight": "lm_head.weight",
    }
    layer_replacements = {
        ".attention.wq.": ".self_attn.q_proj.",
        ".attention.wk.": ".self_attn.k_proj.",
        ".attention.wv.": ".self_attn.v_proj.",
        ".attention.wo.": ".self_attn.o_proj.",
        ".feed_forward.w1.": ".mlp.gate_proj.",
        ".feed_forward.w2.": ".mlp.down_proj.",
        ".feed_forward.w3.": ".mlp.up_proj.",
        ".attention_norm.": ".input_layernorm.",
        ".ffn_norm.": ".post_attention_layernorm.",
    }

    converted_state = {}
    for k, v in raw_state.items():
        new_k = key_map.get(k, k)
        for old_sub, new_sub in layer_replacements.items():
            new_k = new_k.replace(old_sub, new_sub)
        converted_state[new_k] = v

    # Initialize BltPatcher matching facebook/blt-entropy architecture (14 layers, 768 hidden, 12 heads)
    config = BltPatcherConfig(
        vocab_size=260,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=14,
        num_attention_heads=12,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
    )
    model = BltPatcher(config)
    missing, unexpected = model.load_state_dict(converted_state, strict=False)
    print(f"Loaded {repo_id} -> Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    return model.to(dtype=torch.float32, device="cpu").eval()


patcher = load_meta_blt_entropy("facebook/blt-entropy")
bpe_encoder = tiktoken.get_encoding("o200k_base")


class AnalyzeRequest(BaseModel):
    text: str
    entropy_threshold: float = 1.34


def compute_byte_entropies(text: str) -> list[dict]:
    raw_bytes = list(text.encode("utf-8"))
    if not raw_bytes:
        return []

    BOS_ID = 1
    OFFSET = 4
    token_ids = [BOS_ID] + [b + OFFSET for b in raw_bytes]
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device="cpu")

    # BltPatcher returns (prediction_entropies, patch_lengths, logits).
    # Position i of the input is BOS (i=0) or byte i-1, so logits/entropies
    # at position i are the model's distribution for byte i. Dropping the
    # final position (which predicts past the end of the text) therefore
    # aligns entropies[i] and logits[i] with raw_bytes[i]: entropy_nats is
    # how uncertain the model was about this byte before seeing it.
    with torch.no_grad():
        outputs = patcher(input_ids=input_tensor)
        entropies = None
        logits = None
        if hasattr(outputs, "entropies") and outputs.entropies is not None:
            entropies = outputs.entropies
            logits = getattr(outputs, "logits", None)
        elif isinstance(outputs, (tuple, list)):
            # (entropies, patch_lengths, logits) in current transformers
            if len(outputs) >= 1 and torch.is_tensor(outputs[0]) and outputs[0].ndim == 2:
                entropies = outputs[0]
            if len(outputs) >= 3 and torch.is_tensor(outputs[2]) and outputs[2].ndim == 3:
                logits = outputs[2]
            if entropies is None and len(outputs) >= 1 and torch.is_tensor(outputs[0]):
                logits = outputs[0]
        elif hasattr(outputs, "logits"):
            logits = outputs.logits

        if logits is not None:
            # [1, len(raw_bytes) + 1, 260] -> distributions for each byte
            byte_logits = logits[0, : len(raw_bytes), :]
            probs = torch.softmax(byte_logits, dim=-1)
            if entropies is None:
                entropies_nats = (
                    -(probs * torch.log(probs + 1e-12)).sum(dim=-1).reshape(-1).tolist()
                )
            top_probs, top_ids = torch.topk(probs, k=5, dim=-1)
        else:
            probs = None
            top_probs = top_ids = None

        if entropies is not None:
            entropies_nats = entropies.reshape(-1).tolist()
            if len(entropies_nats) == len(raw_bytes) + 1:
                entropies_nats = entropies_nats[:-1]

    results = []
    for idx, (byte_val, ent_nat) in enumerate(zip(raw_bytes, entropies_nats)):
        val = float(ent_nat)
        top_predictions = []
        if top_ids is not None:
            for prob, token_id in zip(top_probs[idx].tolist(), top_ids[idx].tolist()):
                if token_id >= OFFSET:
                    pred_byte = token_id - OFFSET
                    top_predictions.append({
                        "byte": pred_byte,
                        "hex": f"0x{pred_byte:02x}",
                        "char_preview": bytes([pred_byte]).decode("utf-8", errors="replace"),
                        "prob": round(float(prob), 4),
                    })
                else:
                    top_predictions.append({
                        "byte": None,
                        "hex": None,
                        "char_preview": f"<special {token_id}>",
                        "prob": round(float(prob), 4),
                    })
        results.append({
            "index": idx,
            "byte": byte_val,
            "hex": f"0x{byte_val:02x}",
            "char_preview": bytes([byte_val]).decode("utf-8", errors="replace"),
            "entropy_nats": round(val, 4),
            "entropy_bits": round(val / math.log(2), 4),
            # Probability the model assigned to the byte that actually came
            # next, plus its five most likely guesses. Entropy is the spread
            # of that whole distribution; these make the spread concrete.
            "actual_prob": round(float(probs[idx, byte_val + OFFSET]), 4) if probs is not None else None,
            "top_predictions": top_predictions,
        })
    return results


def group_into_patches(byte_stats: list[dict], threshold: float) -> list[dict]:
    if not byte_stats:
        return []

    patches = []
    current_bytes = [byte_stats[0]]

    for i in range(1, len(byte_stats)):
        # entropy_nats[i] is the uncertainty about byte i itself, so a
        # high-entropy byte starts a new patch (matching HF BltPatcher's
        # patch_lengths_from_entropies, which offsets starts the same way).
        if byte_stats[i]["entropy_nats"] > threshold:
            patches.append(current_bytes)
            current_bytes = [byte_stats[i]]
        else:
            current_bytes.append(byte_stats[i])

    if current_bytes:
        patches.append(current_bytes)

    formatted_patches = []
    for p_idx, group in enumerate(patches):
        raw_chunk = bytes([b["byte"] for b in group])
        formatted_patches.append({
            "patch_id": p_idx,
            "text": raw_chunk.decode("utf-8", errors="replace"),
            "byte_length": len(group),
            "max_entropy_nats": max(b["entropy_nats"] for b in group),
            "mean_entropy_nats": round(sum(b["entropy_nats"] for b in group) / len(group), 4),
            "bytes": group,
        })
    return formatted_patches


def get_bpe_tokens(text: str) -> list[dict]:
    token_ids = bpe_encoder.encode(text)
    tokens = []
    for idx, tid in enumerate(token_ids):
        token_bytes = bpe_encoder.decode_single_token_bytes(tid)
        tokens.append({
            "token_id": tid,
            "position": idx,
            "text": token_bytes.decode("utf-8", errors="replace"),
            "byte_length": len(token_bytes),
        })
    return tokens


@app.post("/analyze")
def analyze_text(req: AnalyzeRequest):
    byte_stats = compute_byte_entropies(req.text)
    patches = group_into_patches(byte_stats, req.entropy_threshold)
    bpe_tokens = get_bpe_tokens(req.text)

    return {
        "input_byte_count": len(byte_stats),
        "blt_patch_count": len(patches),
        "bpe_token_count": len(bpe_tokens),
        "compression_ratio_blt": round(len(byte_stats) / max(len(patches), 1), 2),
        "compression_ratio_bpe": round(len(byte_stats) / max(len(bpe_tokens), 1), 2),
        "patches": patches,
        "bpe_tokens": bpe_tokens,
    }

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

