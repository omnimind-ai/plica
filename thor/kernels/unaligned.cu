// Keep both FP32 scaling steps in their reference order. One 16-value block per scale.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
template<int B> struct Pack;
template<> struct Pack<2>{using I=uint16_t;using O=uint2;};
template<> struct Pack<4>{using I=uint32_t;using O=uint4;};
struct alignas(16) Pair {uint4 a,b;};
template<> struct Pack<8>{using I=uint64_t;using O=Pair;};
template<bool Packed>
__device__ __forceinline__ uint32_t cvt(unsigned v,float s) {
  unsigned x,y;
  asm("{.reg .b8 b<4>;mov.b32 {b0,b1,b2,b3},%1;cvt.rn.f16x2.e2m1x2 %0,b0;}" : "=r"(x):"r"(v));
  float a=__half2float(__ushort_as_half(x));
  float b=__half2float(__ushort_as_half(x>>16));
  if constexpr(Packed){
   asm("{.reg .b64 p,q; .reg .f32 l,h; mov.b64 p,{%1,%2};mov.b64 q,{%3,%3};mul.rn.f32x2 p,p,q;mov.b64 {l,h},p; cvt.rn.bf16x2.f32 %0,l,h;}" : "=r"(y) : "f"(a),"f"(b),"f"(s));
  }else{
   asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(y) : "f"(a*s),"f"(b*s));
  }
  return y;
}
template<int B,int K,int R,bool Packed>
__global__ void decode(void const* __restrict__ Q,uint8_t const* __restrict__ S,float const* __restrict__ G,void* __restrict__ Y){
  int n=blockDim.x*blockIdx.x+threadIdx.x;
  int j=n/(8/B)%(K/16),r=n/(K/(2*B));
  int dr=R==4096 ? (r/4096)*4096+(r%2048/64)*128+((r/2048)%2)*64+r%64:r;
  int offset=(r/128)*(K*8)+(j/4)*512+(r%32)*16+((r/32)%4)*4+j%4;
  unsigned c=S[offset];
  // A safetensors payload can start at a non-word boundary.
  auto byte=static_cast<uint8_t const*>(Q)+n*B;
  int shift=int(uintptr_t(byte)&3)*8;
  auto data=reinterpret_cast<uint32_t const*>(uintptr_t(byte)&~uintptr_t(3));
  uint32_t x=__funnelshift_r(data[0],data[1],shift);
  uint64_t code=x;
  if constexpr(B==8)code|=uint64_t(__funnelshift_r(data[1],data[2],shift))<<32;
  unsigned short bits=((c&127)<<7)|((c&128)<<8);
  float scale=__half2float(__ushort_as_half(bits))*256.f*G[r/R];
  typename Pack<B>::O result;
  #pragma unroll
  for(int u=0;u<B;u++) reinterpret_cast<uint32_t*>(&result)[u]=cvt<Packed>(unsigned(code>>(u*8)),scale);
  static_cast<typename Pack<B>::O*>(Y)[dr*(K/(2*B))+n%(K/(2*B))]=result;
}
extern "C" int run(void const*q,uint8_t const*s,float const*g,void*y,int gate,int batch,int threads,int variant,cudaStream_t stream){
 if(threads!=128&&threads!=256&&threads!=512)return -1;
 int count=batch*(gate?4096*256:512*1024);
 #define DO(B,P) case B+int(P): if(gate)decode<B,512,4096,P><<<count/B/threads,threads,0,stream>>>(q,s,g,y);else decode<B,2048,512,P><<<count/B/threads,threads,0,stream>>>(q,s,g,y);break
 switch(variant){DO(4,false);DO(4,true);DO(8,false);DO(8,true);default:return -2;}
 return int(cudaGetLastError());
}
