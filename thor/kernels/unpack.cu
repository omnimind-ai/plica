// Exact packed NVFP4 conversion. One 8-byte load per 16 BF16 outputs.
// Scale indexing follows the original cuBLAS 128-row, K=64 tiles.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t convert(unsigned v,float scale){
  unsigned lohi;
  asm("{.reg .b8 b<4>; mov.b32 {b0,b1,b2,b3},%1; cvt.rn.f16x2.e2m1x2 %0,b0;}" : "=r"(lohi):"r"(v));
  float lo=__half2float(__ushort_as_half(lohi));
  float hi=__half2float(__ushort_as_half(lohi>>16));
  unsigned result;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(lo*scale),"f"(hi*scale));
  return result;
}
template<int K,int R,int V,bool G>
__global__ void unpack8(const uint64_t* __restrict__ q, const unsigned char* __restrict__ s,const float* __restrict__ g,uint4* __restrict__ w){
  int n=blockDim.x*blockIdx.x+threadIdx.x;
  int j=n%(K/16),r=n/(K/16);
  int dstrow=G? (r/4096)*4096+(r%2048/64)*128+((r/2048)%2)*64+r%64:r;
  int scale_index=(r/128)*(K*8)+(j/4)*512+(r%32)*16+((r/32)%4)*4+j%4;
  unsigned c=s[scale_index];
  uint64_t code=q[n];
  unsigned short bits=((c&127)<<7)|((c&128)<<8);
  float scale=__half2float(__ushort_as_half(bits))*256.f*g[r/R];
  int p=2*(dstrow*(K/16)+j);
  uint4 a,b;
  #pragma unroll
  for(int u=0;u<8;u++){
    unsigned elem=convert(code>>(u*8),scale);
    if(u<4)reinterpret_cast<unsigned*>(&a)[u]=elem;
    else reinterpret_cast<unsigned*>(&b)[u-4]=elem;
  }
  if constexpr(V==1) {
    w[p]=a;w[p+1]=b;
  } else if constexpr(V==2) {
    asm volatile("st.global.cs.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(w+p),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w):"memory");
    asm volatile("st.global.cs.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(w+p+1),"r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w):"memory");
  } else {
    asm volatile("st.global.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(w+p),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w):"memory");
  }
}
extern "C" int run(uint64_t const*q,unsigned char const*s,float const*g,uint4*y,int gate,int batch,int threads,int variant,cudaStream_t stream){
 if(threads!=128&&threads!=256&&threads!=512)return -1;
 int blocks=batch*(gate?4096*512:512*2048)/16/threads;
 #define DO(V) if(gate) unpack8<512,4096,V,true><<<blocks,threads,0,stream>>>(q,s,g,y);else unpack8<2048,512,V,false><<<blocks,threads,0,stream>>>(q,s,g,y)
 switch(variant){case 1: DO(1);break; case 2:DO(2);break;case 3:DO(3);break;default:return -2;}
 return int(cudaGetLastError());
}
