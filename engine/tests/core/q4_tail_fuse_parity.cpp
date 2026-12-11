#include "strata/core/tail_hit_masks.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* upload(const std::vector<T>& h) {
    T* d = nullptr; ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}
int main() {
    try {
        cudaStream_t s; ck(cudaStreamCreate(&s));
        constexpr int N = 2048, K = 8;
        std::mt19937 gen(173);
        std::uniform_real_distribution<float> rng(-3.0f, 3.0f);
        int cases = 0, negative = 0;
        for (int T = 1; T <= 8; ++T) for (int pattern = 0; pattern < 5; ++pattern) {
            std::vector<float> p(T*K*N), h(p.size()), w(T*K), sh(T*N), a(sh.size()), b(sh.size());
            std::vector<int32_t> dst, masks(T), expected(T);
            for (float& v : p) v = rng(gen);
            for (float& v : h) v = rng(gen); // stale non-hit rows must be ignored
            for (float& v : w) v = rng(gen);
            for (float& v : sh) v = rng(gen);
            for (int r = T*K-1; r >= 0; --r) {
                const bool hit = pattern == 1 || (pattern == 2 && r % 2 == 0) ||
                                 (pattern == 3 && r % K == K - 1) || (pattern == 4 && gen() % 3 == 0);
                if (hit) { dst.push_back(r); expected[r/K] |= 1 << (r%K); }
            }
            strata::core::prepare_tail_hit_masks(dst.data(), int(dst.size()), masks.data(), T, K);
            if (masks != expected) throw std::runtime_error("host plan mask mismatch");
            auto* dp = upload(p); auto* dh = upload(h); auto* dw = upload(w); auto* ds = upload(sh);
            auto* da = upload(a); auto* db = upload(b); auto* dm = upload(masks);
            std::vector<int32_t> dlist = dst; if (dlist.empty()) dlist.push_back(0);
            auto* dd = upload(dlist); auto* dc = upload(std::vector<int32_t>{int(dst.size())});
            strata::kernels::moe_hit_add(dp, dh, dd, dc, T*K, N, s);
            strata::kernels::native_moe_combine_multi(dp, dw, ds, da, N, K, T, s);
            ck(cudaMemcpyAsync(dp, p.data(), p.size()*4, cudaMemcpyHostToDevice, s));
            strata::kernels::native_moe_combine_multi_hits_masked(dp, dh, dm, dw, ds, db, N, K, T, s);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(a.data(), da, a.size()*4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(b.data(), db, b.size()*4, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), a.size()*4)) throw std::runtime_error("GPU byte parity mismatch");
            if (T == 4 && pattern == 2) {
                masks[0] ^= 1; ck(cudaMemcpy(dm, masks.data(), T*4, cudaMemcpyHostToDevice));
                strata::kernels::native_moe_combine_multi_hits_masked(dp, dh, dm, dw, ds, db, N, K, T, s);
                ck(cudaStreamSynchronize(s)); ck(cudaMemcpy(b.data(), db, b.size()*4, cudaMemcpyDeviceToHost));
                negative = std::memcmp(a.data(), b.data(), a.size()*4) != 0;
                if (!negative) throw std::runtime_error("corrupted mask was not detected");
            }
            for (void* d : { (void*)dp, (void*)dh, (void*)dw, (void*)ds, (void*)da, (void*)db, (void*)dm, (void*)dd, (void*)dc }) ck(cudaFree(d));
            ++cases;
        }
        ck(cudaStreamDestroy(s));
        std::printf("PASS: %d cases, N=2048 K=8 T=1..8, byte parity; corrupted-mask detection=%d\n", cases, negative);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
