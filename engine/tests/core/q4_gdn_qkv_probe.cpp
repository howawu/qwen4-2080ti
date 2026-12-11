#include "strata/kernels/sm75_gdn_qkv.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace q = strata::kernels::sm75_qkv;
constexpr int K = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int M = (int) strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int MAX_T = 4;
constexpr std::size_t GUARD = 256;
constexpr uint32_t SENTINEL = 0x7f7f7f7f;
static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}
struct Buffer {
    uint8_t* base = nullptr;
    std::size_t bytes = 0;
    explicit Buffer(std::size_t n) : bytes(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&base), bytes + 2 * GUARD), "cudaMalloc");
    }
    ~Buffer() { if (base) cudaFree(base); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    uint8_t* data() const { return base + GUARD; }
    void reset(cudaStream_t s) { check(cudaMemsetAsync(base, 0x7f, bytes + 2 * GUARD, s), "guard/reset"); }
    std::vector<uint8_t> read(cudaStream_t s) const {
        std::vector<uint8_t> h(bytes + 2 * GUARD);
        check(cudaMemcpyAsync(h.data(), base, h.size(), cudaMemcpyDeviceToHost, s), "guard/read");
        check(cudaStreamSynchronize(s), "read/sync");
        return h;
    }
    void guards(cudaStream_t s, std::size_t active, const char* name) const {
        const auto h = read(s);
        if (active > bytes) throw std::runtime_error("invalid active guard size");
        for (std::size_t i = 0; i < h.size(); ++i) {
            if ((i < GUARD || i >= GUARD + active) && h[i] != 0x7f)
                throw std::runtime_error(std::string(name) + " guard changed at byte " + std::to_string(i));
        }
    }
};
struct Stream {
    cudaStream_t s = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamDefault), "ordered blocking stream"); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
};
struct Options {
    int type = 0, variant = 0, t = 0, iterations = 200;
    bool parity_only = false, focused = false;
    std::string weights;
};
static bool valid_type(int t) { return t == 12 || t == 13 || t == 14 || t == 23; }
static int block_size(int t) {
    switch (t) { case 12: return 144; case 13: return 176; case 14: return 210; case 23: return 136; }
    throw std::runtime_error("bad type");
}
static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("missing argument after " + a);
            return argv[i];
        };
        if (a == "--type") { const auto v = value(); o.type = v == "all" ? 0 : std::stoi(v); }
        else if (a == "--variant") { const auto v = value(); o.variant = v == "all" ? -1 : std::stoi(v); }
        else if (a == "--t") o.t = std::stoi(value());
        else if (a == "--weights") o.weights = value();
        else if (a == "--iterations") o.iterations = std::stoi(value());
        else if (a == "--parity-only") o.parity_only = true;
        else if (a == "--focused") { o.focused = true; o.parity_only = true; }
        else if (a == "--help") {
            std::printf("benchmark [--type 12|13|14|23|all] [--weights rawfile] [--variant 0|1|all]\n"
                        "          [--t 1..4] [--parity-only] [--focused] [--iterations 200]\n"
                        "Default: all four typed synthetic matrices, variant0, all T.\n"
                        "Raw file is one contiguous GGUF tensor, without header; --weights requires --type.\n"
                        "--focused: one weight/input case, T4 unless --t is supplied, no timing.\n");
            std::exit(0);
        } else throw std::runtime_error("unknown option " + a);
    }
    if ((o.type != 0 && !valid_type(o.type)) || o.variant < -1 || o.variant > 1 ||
        o.t < 0 || o.t > 4 || o.iterations < 1 || o.iterations > 2000)
        throw std::runtime_error("invalid type, variant, T or iterations");
    if (!o.weights.empty() && o.type == 0) throw std::runtime_error("--weights requires an explicit --type");
    return o;
}
static uint32_t rng(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }
static std::vector<uint8_t> synthetic(int type, int pattern) {
    const int bs = block_size(type);
    std::vector<uint8_t> w(std::size_t(M) * (K / 256) * bs);
    uint32_t seed = 0x38102759u ^ uint32_t(type * 137 + pattern);
    const uint16_t scales[] = {0x0000, 0x0001, 0x0400, 0x1800, 0x2800, 0x3400, 0x3800, 0xb800};
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = pattern == 1 ? uint8_t((i & 1) ? 0xff : 0) : uint8_t(rng(seed));
    for (std::size_t b = 0; b < w.size() / bs; ++b) {
        auto* p = w.data() + b * bs;
        uint16_t d = pattern == 2 ? scales[b % 8] : 0x2400;
        if (type == 12 || type == 13) {
            // half2 d,dmin at offset0. Keep both finite and moderate.
            put16(p, d); put16(p + 2, pattern == 2 ? scales[(b + 3) % 7] : 0x1400);
        } else if (type == 14) {
            put16(p + 208, d);
            if (pattern == 1) for (int j = 0; j < 16; ++j) p[192 + j] = uint8_t((j & 1) ? 127 : 128);
        } else {
            put16(p, d);
            if (pattern == 1) { put16(p + 2, 0xffff); for (int j = 0; j < 4; ++j) p[4 + j] = 0; }
        }
    }
    return w;
}
static std::vector<uint8_t> load_weights(const std::string& path, std::size_t bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() != std::streamoff(bytes))
        throw std::runtime_error("raw weight file must contain exactly " + std::to_string(bytes) + " bytes");
    std::vector<uint8_t> w(bytes);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size()));
    if (!f) throw std::runtime_error("weight file read failed");
    return w;
}
static std::vector<float> input(int t, int pattern) {
    std::vector<float> x(std::size_t(t) * K);
    uint32_t seed = 0x193ca725u + uint32_t(t);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (pattern == 0) x[i] = float(int(rng(seed) % 8193) - 4096) * (1.0f / 2048.0f);
        if (pattern == 1) x[i] = 0.0f;
        if (pattern == 2) x[i] = (i & 1) ? -1.0f : 1.0f;
        if (pattern == 3) x[i] = i % 32 == 0 ? (i & 32 ? -0.00006103515625f : 0.00006103515625f) : 0.0f;
    }
    return x;
}
static void compare(const Buffer& a, const Buffer& b, int t, cudaStream_t s, const char* context) {
    const std::size_t active = std::size_t(t) * M * sizeof(float);
    a.guards(s, active, "oracle/output"); b.guards(s, active, "candidate/output");
    const auto ha = a.read(s), hb = b.read(s);
    for (int i = 0; i < t * M; ++i) {
        uint32_t u, v;
        std::memcpy(&u, ha.data() + GUARD + std::size_t(i) * 4, 4);
        std::memcpy(&v, hb.data() + GUARD + std::size_t(i) * 4, 4);
        if (u == SENTINEL || v == SENTINEL || u != v) {
            std::fprintf(stderr, "%s mismatch/output-not-written col=%d row=%d ref=%08x got=%08x\n", context, i / M, i % M, u, v);
            throw std::runtime_error("bitwise parity failed");
        }
    }
}
struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
    template<typename Fn> void capture(cudaStream_t s, Fn fn) {
        check(cudaStreamSynchronize(s), "pre-capture/sync");
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "capture/begin");
        fn();
        check(cudaStreamEndCapture(s, &graph), "capture/end");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph/instantiate");
    }
    double timed(cudaStream_t s, int iterations) const {
        cudaEvent_t first = nullptr, last = nullptr;
        check(cudaEventCreate(&first), "event/create"); check(cudaEventCreate(&last), "event/create");
        check(cudaEventRecord(first, s), "event/start");
        for (int i = 0; i < iterations; ++i) check(cudaGraphLaunch(exec, s), "graph/replay");
        check(cudaEventRecord(last, s), "event/end"); check(cudaEventSynchronize(last), "event/sync");
        float ms = 0; check(cudaEventElapsedTime(&ms, first, last), "event/elapsed");
        cudaEventDestroy(first); cudaEventDestroy(last);
        return double(ms) * 1000.0 / iterations;
    }
};
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end()); return (v[7] + v[8]) * 0.5;
}
static void run_type(const Options& o, int type, cudaStream_t s, int l2_bytes) {
    const std::size_t wbytes = std::size_t(M) * (K / 256) * block_size(type);
    if (wbytes <= std::size_t(l2_bytes)) throw std::runtime_error("matrix must exceed actual device L2");
    if (k::native_mmvq_weight_bytes(type, K, M) != wbytes) throw std::runtime_error("baseline block byte size mismatch");
    Buffer w(wbytes), x(std::size_t(MAX_T) * K * 4), xq(k::native_q8_1_bytes(K, MAX_T));
    Buffer ref(std::size_t(MAX_T) * M * 4), got(std::size_t(MAX_T) * M * 4);
    const int first_t = o.t ? o.t : o.focused ? 4 : 1, last_t = o.t ? o.t : 4;
    const int first_variant = o.variant < 0 ? 0 : o.variant, last_variant = o.variant < 0 ? 1 : o.variant;
    const int weight_cases = o.focused ? 1 : o.weights.empty() ? 3 : 4;
    const int input_cases = o.focused ? 1 : 4;
    std::printf("stock_interleaved_for_T1=%d K=%d M=%d\n",
                (int) k::native_mmvq_il_supported(type, 1, M), K, M);
    std::printf("type=%d bytes=%zu device_L2=%d raw=%s\n", type, wbytes, l2_bytes, o.weights.empty() ? "synthetic" : o.weights.c_str());
    for (int wp = 0; wp < weight_cases; ++wp) {
        auto hw = !o.weights.empty() && wp == 0 ? load_weights(o.weights, wbytes)
                                               : synthetic(type, !o.weights.empty() ? wp - 1 : wp);
        w.reset(s); check(cudaMemcpyAsync(w.data(), hw.data(), hw.size(), cudaMemcpyHostToDevice, s), "weights/H2D");
        for (int t = first_t; t <= last_t; ++t) for (int ip = 0; ip < input_cases; ++ip) {
            const auto hx = input(t, ip);
            x.reset(s); xq.reset(s);
            check(cudaMemcpyAsync(x.data(), hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, s), "input/H2D");
            // Both paths consume exactly the same native_quantize_q8_1 output.
            k::native_quantize_q8_1(reinterpret_cast<const float*>(x.data()), xq.data(), K, t, s);
            for (int v = first_variant; v <= last_variant; ++v) {
                ref.reset(s); got.reset(s);
                k::native_mmvq(type, w.data(), xq.data(), reinterpret_cast<float*>(ref.data()), K, M, t, s);
                q::variant(type, w.data(), xq.data(), reinterpret_cast<float*>(got.data()), K, M, t, s, v);
                check(cudaStreamSynchronize(s), "parity/sync");
                compare(ref, got, t, s, "native_mmvq");
                xq.guards(s, k::native_q8_1_bytes(K, t), "q8_1");
                std::printf("parity PASS type=%d T=%d variant=%d weight_pattern=%d input_pattern=%d outputs=%d\n", type, t, v, wp, ip, t * M);
                if (!o.parity_only && wp == 0 && ip == 0) {
                    Graph a, b;
                    a.capture(s, [&] {
                        k::native_quantize_q8_1(reinterpret_cast<const float*>(x.data()), xq.data(), K, t, s);
                        k::native_mmvq(type, w.data(), xq.data(), reinterpret_cast<float*>(ref.data()), K, M, t, s);
                    });
                    b.capture(s, [&] {
                        k::native_quantize_q8_1(reinterpret_cast<const float*>(x.data()), xq.data(), K, t, s);
                        q::variant(type, w.data(), xq.data(), reinterpret_cast<float*>(got.data()), K, M, t, s, v);
                    });
                    for (int i = 0; i < 10; ++i) { check(cudaGraphLaunch(a.exec, s), "warmup/A"); check(cudaGraphLaunch(b.exec, s), "warmup/B"); }
                    check(cudaStreamSynchronize(s), "warmup/sync");
                    std::vector<double> av, bv;
                    for (int round = 0; round < 8; ++round) {
                        av.push_back(a.timed(s, o.iterations)); bv.push_back(b.timed(s, o.iterations));
                        bv.push_back(b.timed(s, o.iterations)); av.push_back(a.timed(s, o.iterations));
                    }
                    compare(ref, got, t, s, "graph complete path");
                    std::printf("ABBA8 type=%d T=%d variant=%d iterations=%d quantize_included=1 bytes_gt_L2=1 oracle_us=%.6f candidate_us=%.6f speedup=%.6f\n",
                                type, t, v, o.iterations, median(av), median(bv), median(av) / median(bv));
                }
            }
            x.guards(s, hx.size() * 4, "input");
        }
        w.guards(s, wbytes, "weights");
    }
}
int main(int argc, char** argv) {
    try {
        const auto o = parse(argc, argv);
        int device = 0; cudaDeviceProp p{};
        check(cudaGetDevice(&device), "device"); check(cudaGetDeviceProperties(&p, device), "properties");
        if (p.major != 7 || p.minor != 5) throw std::runtime_error("benchmark requires actual SM75");
        k::native_mmvq_set_multi_exact(true);
        for (int type : {12, 13, 14, 23}) {
            if (o.type && o.type != type) continue;
            for (int t = 1; t <= 4; ++t) if (!q::supported(type, K, M, t)) throw std::runtime_error("supported rejected intended shape");
        }
        if (q::supported(8, K, M, 1) || q::supported(23, K + 256, M, 1) || q::supported(23, K, M + 1, 1) ||
            q::supported(23, K, M, 0) || q::supported(23, K, M, 5)) throw std::runtime_error("supported accepted an invalid type/shape");
        k::native_mmvq_set_multi_exact(false);
        if (q::supported(23, K, M, 2)) throw std::runtime_error("supported accepted non-exact multi layout");
        k::native_mmvq_set_multi_exact(true);
        Stream stream;
        std::printf("device=%s sm=%d%d ordered_stream=cudaStreamDefault multi_exact=1 seed=fixed\n", p.name, p.major, p.minor);
        for (int type : {12, 13, 14, 23}) if (!o.type || o.type == type) run_type(o, type, stream.s, p.l2CacheSize);
        std::printf("ALL PARITY AND GUARDS PASS\n");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
