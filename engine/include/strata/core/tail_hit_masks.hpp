#pragma once
#include <cstdint>

namespace strata::core {
// Keep the original plan's 32-byte group alignment, including odd max_t.
constexpr int tail_mask_words(int n_tok) { return (n_tok + 7) & ~7; }
// Plan rows are unique and in [0, n_tok * k). Unlisted rows are CPU results
// (or the existing tail-skip zeros), and must never read the stale hit buffer.
inline void prepare_tail_hit_masks(const int32_t* dst, int count, int32_t* masks, int n_tok, int k) {
    for (int t = 0; t < n_tok; ++t) masks[t] = 0;
    for (int h = 0; h < count; ++h) masks[dst[h] / k] |= 1 << (dst[h] % k);
}
}
