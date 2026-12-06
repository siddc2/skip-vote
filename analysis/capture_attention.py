"""Capture real attention inputs (Q, K, V) from a Hugging Face model at one decode step, for the XQA harness.

What is captured: the model reads a prompt of exactly --seq tokens. At the last prompt token (the step that produces
the first answer token) each hooked layer's attention sees one query per Q head and --seq keys/values per KV head.
Those are the tensors the kernel takes: post-RoPE Q and K (the kernel applies no RoPE), raw V, and it computes
softmax(q.k / sqrt(headDim)) . V itself. One "entry" per hooked layer.

File layout (little-endian), read by trtllm/cpp/kernels/xqa/test/cs598Capture.h (XQA_CAPTURE=<file>):
  char[8] "CS598CAP"; uint32 version=1, nbEntries, seqLen, nbQHeads, nbKHeads, headElems
  per entry: float32 Q[nbQHeads][headElems], K[nbKHeads][seqLen][headElems], V[nbKHeads][seqLen][headElems]
Q head h belongs to KV head h // (nbQHeads / nbKHeads), the same grouping as the harness (qHeads[headGrpSize * kvHead + i]).
Values are stored as float32; the harness converts them to its compiled element types (BF16, or FP8 for the cache).

Default model Qwen/Qwen3-8B: 32 Q / 8 KV heads, head dim 128 = the repo's `llama` build shape. No open model has
the paper shape (64 Q / 4 KV), and we do not pad or repeat heads to fake it.

Usage (laptop, no GPU needed; MPS or CPU):
  python analysis/capture_attention.py --seq 1024 --model Qwen/Qwen3-0.6B --out /tmp/small.cap      # smoke test
  python analysis/capture_attention.py --seq 16384 --out captures/qwen3-8b-narrativeqa-16k.cap
"""
import argparse
import json
import math
import struct
import zipfile

import numpy as np
import torch


def longbench_prompt(tokenizer, subset, seq, sample):
    """A LongBench sample as chat-template token ids, middle-truncated to exactly `seq` tokens (LongBench's own rule)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(path) as z:
        rows = [json.loads(line) for line in z.read(f"data/{subset}.jsonl").decode().splitlines() if line.strip()]
    seen = 0
    for idx, row in enumerate(rows):
        text = (f"Read the following text and answer the question briefly.\n\n{row['context']}\n\n"
                f"Now answer the question based on the text above.\n\nQuestion: {row['input']}")
        kwargs = dict(add_generation_prompt=True, tokenize=False)
        try:
            chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], enable_thinking=False, **kwargs)
        except TypeError:
            chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], **kwargs)
        ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
        if len(ids) < seq:
            continue
        if seen < sample:
            seen += 1
            continue
        half = seq // 2
        return ids[:half] + ids[len(ids) - (seq - half):], {"dataset": "THUDM/LongBench", "subset": subset,
                                                             "row": idx, "id": row.get("_id"),
                                                             "tokens_before_truncation": len(ids)}
    raise SystemExit(f"no {subset} sample with >= {seq} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--name", default=None, help="model name to record when --model is a local folder")
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--subset", default="narrativeqa", help="LongBench subset (data/<subset>.jsonl)")
    ap.add_argument("--sample", type=int, default=0, help="use the Nth sample that is long enough")
    ap.add_argument("--layers", default="auto", help="'auto' = early, middle, late; 'all'; or e.g. 4,18,31")
    ap.add_argument("--chunk", type=int, default=1024, help="prefill chunk (bounds attention memory)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", help="auto = float16 on mps/cuda, float32 on cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = {"auto": torch.float32 if dev == "cpu" else torch.float16, "float16": torch.float16,
             "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    captured = {}  # layer -> dict(q, k, v)
    state = {"layers": (), "armed": False}

    def capture_attention(module, query, key, value, attention_mask, scaling=None, **kw):
        # query [1, nbQHeads, T, d] (post-RoPE), key/value [1, nbKHeads, S, d] = the whole cache incl. this chunk.
        # We compute the attention here instead of calling the library's SDPA wrapper: with a chunked prefill
        # (T < S, no mask) transformers 5.x crops the keys to the first T positions, which is wrong for us.
        # Batch is 1 with no padding, so the mask is purely causal: query i sits at position S - T + i.
        layer = getattr(module, "layer_idx", None)
        if state["armed"] and layer in state["layers"]:
            captured[layer] = {"q": query[0, :, -1].float().cpu().numpy(), "k": key[0].float().cpu().numpy(),
                               "v": value[0].float().cpu().numpy()}
        t, s = query.shape[2], key.shape[2]
        rep = query.shape[1] // key.shape[1]
        mask = torch.ones(t, s, dtype=torch.bool, device=query.device).tril(diagonal=s - t)
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key.repeat_interleave(rep, dim=1), value.repeat_interleave(rep, dim=1), attn_mask=mask,
            scale=scaling)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("cs598_capture", capture_attention)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="cs598_capture")
    model.to(dev).eval()
    cfg = model.config
    nb_layers, nb_q, nb_k = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // nb_q
    if args.layers == "auto":
        layers = sorted({nb_layers // 8, nb_layers // 2, nb_layers - 1 - nb_layers // 8})
    elif args.layers == "all":
        layers = list(range(nb_layers))
    else:
        layers = [int(x) for x in args.layers.split(",")]
    state["layers"] = set(layers)
    print(f"model {args.model}: {nb_layers} layers, {nb_q} Q heads, {nb_k} KV heads, head dim {head}; "
          f"device {dev} {dtype}; hooking layers {layers}")

    ids, prompt_meta = longbench_prompt(tok, args.subset, args.seq, args.sample)
    assert len(ids) == args.seq

    # The model's own attention output at the last token (input of o_proj), to self-check the captured tensors.
    attn_out = {}
    hooks = []
    for layer in layers:
        attn = model.model.layers[layer].self_attn
        hooks.append(attn.o_proj.register_forward_pre_hook(
            lambda m, inp, layer=layer: attn_out.__setitem__(layer, inp[0][0, -1].float().cpu().numpy())
            if state["armed"] else None))

    past = None
    with torch.no_grad():
        for beg in range(0, args.seq, args.chunk):
            end = min(beg + args.chunk, args.seq)
            state["armed"] = end == args.seq  # capture only in the chunk that holds the last token
            out = model(input_ids=torch.tensor([ids[beg:end]], device=dev), past_key_values=past, use_cache=True)
            past = out.past_key_values
            print(f"  prefill {end}/{args.seq}", flush=True)
    next_id = int(out.logits[0, -1].float().argmax())
    for h in hooks:
        h.remove()

    # Self-check: full attention recomputed from the captured Q/K/V must equal what the model computed.
    grp = nb_q // nb_k
    check = {}
    for layer in layers:
        c = captured[layer]
        assert c["q"].shape == (nb_q, head) and c["k"].shape == (nb_k, args.seq, head) == c["v"].shape, \
            (c["q"].shape, c["k"].shape, c["v"].shape)
        assert all(np.isfinite(c[x]).all() for x in "qkv"), f"non-finite values in layer {layer}"
        ref = np.empty((nb_q, head), np.float32)
        for h in range(nb_q):
            s = (c["k"][h // grp].astype(np.float64) @ c["q"][h].astype(np.float64)) / math.sqrt(head)
            p = np.exp(s - s.max())
            ref[h] = (p / p.sum()) @ c["v"][h // grp].astype(np.float64)
        got = attn_out[layer].reshape(nb_q, head)
        err = float(np.abs(ref - got).max())
        scale = float(np.abs(got).max())
        check[layer] = {"max_abs_err": err, "max_abs_value": scale}
        print(f"  layer {layer}: recomputed attention vs model: max abs err {err:.4g} (values up to {scale:.4g}); "
              f"|Q| max {np.abs(c['q']).max():.3g}, |K| max {np.abs(c['k']).max():.3g}, |V| max {np.abs(c['v']).max():.3g}")
        assert err <= 0.02 * scale + 1e-3, "captured Q/K/V do not reproduce the model's attention output"

    with open(args.out, "wb") as f:
        f.write(b"CS598CAP")
        f.write(struct.pack("<6I", 1, len(layers), args.seq, nb_q, nb_k, head))
        for layer in layers:
            for x in "qkv":
                f.write(np.ascontiguousarray(captured[layer][x], dtype="<f4").tobytes())
    meta = {"model": args.name or args.model, "device": dev, "dtype": str(dtype), "layers": layers, "seq": args.seq,
            "nbQHeads": nb_q, "nbKHeads": nb_k, "headElems": head, "prompt": prompt_meta,
            "decode_step": "last prompt token (query that produces the first answer token)",
            "next_token": tok.decode([next_id]), "self_check": check}
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.out} ({len(layers)} entries) and {args.out}.json; next token would be {tok.decode([next_id])!r}")


if __name__ == "__main__":
    main()
