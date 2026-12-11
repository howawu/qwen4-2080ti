#pragma once

namespace strata::kernels::sm75_qkv {
// Raw GGUF Q4_K(12), Q5_K(13), Q6_K(14), IQ4_XS(23), K2560/M10240/T1..4.
// Q8_1 activation columns and output columns are contiguous, as native_mmvq.
// supported probes and caches the current CUDA device; only real SM75 is accepted.
bool supported(int type, int n_in, int n_out, int ncols);
void run(int type, const void* weights, const void* q8, float* y,
         int n_in, int n_out, int ncols, void* stream);
// 0: four independent physical warps/block; 1: eight. Default run selects 0.
void variant(int type, const void* weights, const void* q8, float* y,
             int n_in, int n_out, int ncols, void* stream, int variant_id);
}
