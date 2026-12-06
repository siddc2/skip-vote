"""How many CTAs each sequence is split across (nbSubSeqPerSeq), under two rules.

ours:     computeNbSubSeqPerSeqHopperF8MHA in our vendored mha_sm90.cu (upstream main @823851e).
artifact: the same function in the BLASST artifact's fork (pengbowang-nv/TensorRT-LLM @ae01297), whose
          constants are "inlined from decoderXQAConstants.h", i.e. TensorRT-LLM's runtime rule.
Both kernels honor XQA_NB_SUB_SEQ to override the choice.
"""
import math

TILE = 64  # gemm0CtaTileNbTokens


def ours(nb_sms, bs, kv_heads, seq):
    # C++: integer division happens before "* factor"
    v = round((nb_sms * 3 // (bs * kv_heads)) * 0.25)
    return min(max(1, v), math.ceil(seq / TILE))


def artifact(nb_sms, bs, kv_heads, seq):
    m = seq // 128
    m = min(m, round(math.sqrt(m * 8.0)))
    m = max(m, 1)
    adj = (bs * kv_heads * m / nb_sms) / 8
    if adj > 1.0:
        m = math.floor(m / adj)
    m = max(m, 1)
    return max(min(m, 6000 // bs), 1)


if __name__ == "__main__":
    for shape, kv in (("paper", 4), ("llama", 8)):
        for seq in (16384, 65536):
            print(f"{shape} seq={seq}")
            for bs in (1, 4, 8, 16, 32, 33, 64, 66, 99, 128):
                o, a = ours(132, bs, kv, seq), artifact(132, bs, kv, seq)
                print(f"  bs{bs:4d}  ours {o:3d} sub-seq ({o*bs*kv:5d} CTAs, {math.ceil(seq/TILE/o):4d} tiles/CTA)"
                      f"   artifact {a:3d} ({a*bs*kv:5d} CTAs, {math.ceil(seq/TILE/a):4d} tiles/CTA)")
