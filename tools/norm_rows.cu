// The pinned 24576-element row uses 512 lanes, 4 contiguous values per load.
// Group four separate sums, shuffle within each warp, then halve across warps.
#include <cuda_runtime.h>

namespace {
__device__ __forceinline__ float bf(unsigned x) {
    return __uint_as_float(x << 16);
}

template<int columns, int threads, bool normalize, bool mean_only=false>
__global__ void norm_rows(const uint2 *__restrict__ x, float4 *__restrict__ y, float *inv) {
    constexpr int iters = columns/(threads*4);
    static_assert(columns == threads*4*iters);
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned pos = row*(columns/4)+tid;
    float4 acc = {0,0,0,0};
    uint2 values[iters];
    #pragma unroll
    for (int i=0; i<iters; i++) {
        uint2 v=values[i]=x[pos+i*threads];
        float a=bf(v.x), b=bf(v.x>>16), c=bf(v.y), d=bf(v.y>>16);
        acc.x+=a*a;
        acc.y+=b*b;
        acc.z+=c*c;
        acc.w+=d*d;
    }
    constexpr int warps=threads/32;
    __shared__ float p[warps];
    float sum=((acc.x+acc.y)+acc.z)+acc.w;
    #pragma unroll
    for(int offset=16; offset>0; offset/=2)
        sum+=__shfl_down_sync(0xffffffffu,sum,offset);
    if ((tid&31)==0) p[tid/32]=sum;
    __syncthreads();
    if (tid<32) {
        float total=tid<warps ? p[tid] : 0.0f;
        #pragma unroll
        for(int offset=warps/2;offset>0;offset/=2)
            total+=__shfl_down_sync(0xffffffffu,total,offset);
        if (tid==0) {
            const float z=rsqrtf(total*(1.f/columns)+1e-6f);
            p[0]=z;
            if(inv) inv[row]=mean_only ? total*(1.f/columns) : z;
        }
    }
    if (normalize) {
        __syncthreads();
        float z=p[0];
        #pragma unroll
        for(int i=0; i<iters; i++) {
            uint2 v=values[i];
            y[pos+i*threads]=make_float4(bf(v.x)*z,bf(v.x>>16)*z,bf(v.y)*z,bf(v.y>>16)*z);
        }
    }
}
} // namespace

extern "C" int norm4(void *x, void *y, void *inv, int rows, int threads, cudaStream_t stream) {
    auto in=static_cast<const uint2*>(x);
    auto out=static_cast<float4*>(y);
    auto scale=static_cast<float*>(inv);
    if (threads==512) {
        if (out) norm_rows<24576,512,true><<<rows,512,0,stream>>>(in,out,scale);
        else norm_rows<24576,512,false><<<rows,512,0,stream>>>(in,out,scale);
    } else if (threads==256 && !out) {
        norm_rows<24576,256,false><<<rows,256,0,stream>>>(in,out,scale);
    } else if (threads==-512 && !out && scale) {
        norm_rows<24576,512,false,true><<<rows,512,0,stream>>>(in,out,scale);
    } else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}
