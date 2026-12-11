#include "strata/core/tail_hit_masks.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* upload(const std::vector<T>& h) {
    T* d = nullptr; ck(cudaMalloc(&d, h.size()*sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); return d;
}
int main() {
    try {
        constexpr int N = 2048, K = 8;
        cudaStream_t s; ck(cudaStreamCreate(&s));
        std::mt19937 gen(174); std::uniform_real_distribution<float> rng(-3,3);
        int cases=0, negative=0;
        for (int T=1; T<=8; ++T) for (int pattern=0; pattern<5; ++pattern) {
            std::vector<float> cpu(T*K*N), hit(cpu.size()), poison(cpu.size(), std::numeric_limits<float>::quiet_NaN());
            std::vector<float> w(T*K), sh(T*N), a(sh.size()), b(sh.size()), retained(cpu.size());
            std::vector<int32_t> rows, masks(T);
            for (float& x:cpu) x=rng(gen);
            for (float& x:hit) x=rng(gen);
            for (float& x:w) x=rng(gen);
            for (float& x:sh) x=rng(gen);
            for (size_t i=0; i<hit.size(); i+=17) hit[i]=0.0f;
            for (size_t i=1; i<hit.size(); i+=19) hit[i]=-0.0f;
            for (size_t i=2; i<hit.size(); i+=23) hit[i]=std::numeric_limits<float>::denorm_min();
            for (size_t i=3; i<hit.size(); i+=29) hit[i]=-std::numeric_limits<float>::denorm_min();
            for (int r=T*K-1; r>=0; --r) {
                bool gpu=pattern==1 || (pattern==2 && r%2==0) || (pattern==3 && r % K == K - 1) || (pattern==4 && gen()%3==0);
                if (gpu) { rows.push_back(r); std::fill(cpu.begin()+r*N,cpu.begin()+(r+1)*N,std::numeric_limits<float>::quiet_NaN()); }
            }
            strata::core::prepare_tail_hit_masks(rows.data(),int(rows.size()),masks.data(), T, K);
            float *hm=nullptr, *mm=nullptr;
            ck(cudaHostAlloc(&hm,cpu.size()*4,cudaHostAllocMapped)); ck(cudaHostGetDevicePointer(&mm,hm,0));
            std::copy(cpu.begin(),cpu.end(),hm);
            auto* pa=upload(poison); auto* dh=upload(hit); auto* dw=upload(w); auto* ds=upload(sh);
            auto* da=upload(a); auto* db=upload(b); auto* dm=upload(masks);
            auto list=rows; if (list.empty()) list.push_back(0);
            auto* dl=upload(list); auto* dc=upload(std::vector<int32_t>{int(rows.size())});
            cudaGraph_t graph; cudaGraphExec_t exec;
            ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            strata::kernels::copy_rows_from_mapped(pa,mm,T*K,N,dl,dc,s);
            strata::kernels::native_moe_combine_multi_hits_masked(pa,dh,dm,dw,ds,da,N,K,T,s);
            strata::kernels::native_moe_combine_multi_mapped_cpu(mm,dh,dm,dw,ds,db,N,K,T,s);
            ck(cudaStreamEndCapture(s,&graph)); ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
            for (int replay=0; replay<2; ++replay) {
                if (replay) for (int r=0; r<T*K; ++r) if (!((masks[r/K]>>(r%K))&1))
                    for (int j=0; j<N; ++j) hm[r*N+j]=cpu[r*N+j]=-cpu[r*N+j]+float(r+1)*0.125f;
                ck(cudaGraphLaunch(exec,s));
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(a.data(),da,a.size()*4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));

            if (std::memcmp(a.data(),b.data(),a.size()*4)) throw std::runtime_error("mapped copy/combine byte parity mismatch");
            if (std::memcmp(hm,cpu.data(),cpu.size()*4)) throw std::runtime_error("mapped input was unexpectedly written");
            }
            ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
            if (T==3 && pattern==2) {
                masks[0]^=1; ck(cudaMemcpy(dm,masks.data(),T*4,cudaMemcpyHostToDevice));
                strata::kernels::native_moe_combine_multi_mapped_cpu(mm,dh,dm,dw,ds,db,N,K,T,s);
                ck(cudaStreamSynchronize(s)); ck(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));
                negative=std::memcmp(a.data(),b.data(),a.size()*4)!=0;
                if (!negative) throw std::runtime_error("stale-row negative control was not detected");
            }
            for (void* d:{(void*)pa,(void*)dh,(void*)dw,(void*)ds,(void*)da,(void*)db,(void*)dm,(void*)dl,(void*)dc}) ck(cudaFree(d));
            ck(cudaFreeHost(hm)); ++cases;
        }
        ck(cudaStreamDestroy(s));
        std::printf("PASS: %d mapped-host cases, N=2048 K=8 T=1..8; byte parity, two graph replays with changed CPU values, stale GPU-row poison, signed-zero/subnormal inputs; wrong-mask detection=%d\n",cases,negative);
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
