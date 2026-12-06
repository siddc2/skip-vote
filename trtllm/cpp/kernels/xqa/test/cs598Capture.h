// CS598: reader for attention inputs captured from a real model (analysis/capture_attention.py).
// Harness-only and standard C++ only (no CUDA), so it can be compiled and tested on a laptop
// (analysis/test_capture_reader.cpp). Used by test.cpp when XQA_CAPTURE=<file> is set; random inputs stay the default.
//
// File layout (little-endian):
//   char[8] "CS598CAP"; uint32 version=1, nbEntries, seqLen, nbQHeads, nbKHeads, headElems
//   per entry: float32 Q[nbQHeads][headElems], K[nbKHeads][seqLen][headElems], V[nbKHeads][seqLen][headElems]
// One entry = one (prompt, layer) at one decode step. Q and K are post-RoPE; scores are q.k / sqrt(headElems).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct Cs598Capture
{
    uint32_t nbEntries = 0, seqLen = 0, nbQHeads = 0, nbKHeads = 0, headElems = 0;
    std::vector<float> data;

    size_t entryElems() const
    {
        return size_t(headElems) * (nbQHeads + 2 * size_t(nbKHeads) * seqLen);
    }
    // headElems floats of Q head `qHead` of entry `e`
    float const* q(uint32_t e, uint32_t qHead) const
    {
        return data.data() + entryElems() * e + size_t(headElems) * qHead;
    }
    // headElems floats of the key (isK) or value at token `pos` of KV head `kvHead` of entry `e`
    float const* kv(uint32_t e, bool isK, uint32_t kvHead, uint32_t pos) const
    {
        size_t const kvBase = size_t(headElems) * nbQHeads + (isK ? 0 : size_t(headElems) * nbKHeads * seqLen);
        return data.data() + entryElems() * e + kvBase + size_t(headElems) * (size_t(kvHead) * seqLen + pos);
    }
};

// Throws std::runtime_error with a readable message if the file is missing, malformed, or its shape differs from
// the shape this binary was compiled for / the sequence length of this run. We never pad, crop or repeat heads.
inline Cs598Capture cs598LoadCapture(
    char const* path, uint32_t seqLen, uint32_t nbQHeads, uint32_t nbKHeads, uint32_t headElems)
{
    auto fail = [&](std::string const& why) -> void
    { throw std::runtime_error(std::string("XQA_CAPTURE ") + path + ": " + why); };
    FILE* const f = std::fopen(path, "rb");
    if (f == nullptr)
    {
        fail("cannot open");
    }
    Cs598Capture c;
    char magic[8];
    uint32_t hdr[6];
    if (std::fread(magic, 1, 8, f) != 8 || std::fread(hdr, sizeof(uint32_t), 6, f) != 6
        || std::memcmp(magic, "CS598CAP", 8) != 0 || hdr[0] != 1)
    {
        std::fclose(f);
        fail("bad header");
    }
    c.nbEntries = hdr[1], c.seqLen = hdr[2], c.nbQHeads = hdr[3], c.nbKHeads = hdr[4], c.headElems = hdr[5];
    if (c.nbEntries == 0 || c.seqLen != seqLen || c.nbQHeads != nbQHeads || c.nbKHeads != nbKHeads
        || c.headElems != headElems)
    {
        std::fclose(f);
        fail("shape mismatch: file has seq=" + std::to_string(c.seqLen) + " qHeads=" + std::to_string(c.nbQHeads)
            + " kvHeads=" + std::to_string(c.nbKHeads) + " headElems=" + std::to_string(c.headElems) + ", this run needs seq="
            + std::to_string(seqLen) + " qHeads=" + std::to_string(nbQHeads) + " kvHeads=" + std::to_string(nbKHeads)
            + " headElems=" + std::to_string(headElems));
    }
    c.data.resize(c.entryElems() * c.nbEntries);
    size_t const got = std::fread(c.data.data(), sizeof(float), c.data.size(), f);
    bool const atEnd = std::fgetc(f) == EOF;
    std::fclose(f);
    if (got != c.data.size() || !atEnd)
    {
        fail("file size does not match its header");
    }
    return c;
}
