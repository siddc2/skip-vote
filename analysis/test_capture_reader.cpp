// Laptop test for the harness's capture reader (trtllm/cpp/kernels/xqa/test/cs598Capture.h). No CUDA needed.
//   c++ -std=c++17 -O2 analysis/test_capture_reader.cpp -o /tmp/test_capture_reader
//   /tmp/test_capture_reader <file.cap> <seq> <qHeads> <kvHeads> <headElems>
// Prints the same CHECKSUM lines as `python analysis/capture_skips.py <file.cap> --checksums`; the two must agree.
// It walks the file through the same accessors (q(), kv()) the harness uses, in the harness's loop order.
#include "../trtllm/cpp/kernels/xqa/test/cs598Capture.h"
#include <cstdlib>

int main(int argc, char** argv)
{
    if (argc != 6)
    {
        fprintf(stderr, "usage: %s <file.cap> <seq> <qHeads> <kvHeads> <headElems>\n", argv[0]);
        return 2;
    }
    try
    {
        auto const c = cs598LoadCapture(argv[1], atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
        for (uint32_t e = 0; e < c.nbEntries; e++)
        {
            double sum[3] = {0, 0, 0};
            size_t idx = 0;
            for (uint32_t h = 0; h < c.nbQHeads; h++)
            {
                for (uint32_t i = 0; i < c.headElems; i++, idx++)
                {
                    sum[0] += double(c.q(e, h)[i]) * (idx % 7 + 1);
                }
            }
            for (int kv = 0; kv < 2; kv++)
            {
                idx = 0;
                for (uint32_t h = 0; h < c.nbKHeads; h++)
                {
                    for (uint32_t pos = 0; pos < c.seqLen; pos++)
                    {
                        for (uint32_t i = 0; i < c.headElems; i++, idx++)
                        {
                            sum[1 + kv] += double(c.kv(e, kv == 0, h, pos)[i]) * (idx % 7 + 1);
                        }
                    }
                }
            }
            printf("CHECKSUM entry=%u q=%.6f k=%.6f v=%.6f k[h1][pos5][3]=%.6f v[h%u][pos%u][%u]=%.6f\n", e, sum[0], sum[1],
                sum[2], c.kv(e, true, 1, 5)[3], c.nbKHeads - 1, c.seqLen - 1, c.headElems - 1,
                c.kv(e, false, c.nbKHeads - 1, c.seqLen - 1)[c.headElems - 1]);
        }
    }
    catch (std::exception const& ex)
    {
        fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
    return 0;
}
