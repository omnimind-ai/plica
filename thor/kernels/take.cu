#include <cuda_runtime.h>
#include <stdint.h>
template<int V>
__global__ void take_512(const uint4* __restrict__ x,const int64_t* __restrict__ ids,uint4* __restrict__ y,int n) {
  int per=V<3 ? 64:32;
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  int r=t/per, j=t%per;
  if(r>=n)return;
  int src=int(ids[r]);
  if constexpr(V==1){
    y[r*64+j]=x[src*64+j];
  }else if constexpr(V==2){
    uint4 a=x[src*64+j];
    asm volatile("st.global.cs.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(y+r*64+j),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w):"memory");
  }else if constexpr(V==3){
    uint4 a,b;
    asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w),"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(x+src*64+2*j):"memory");
    asm volatile("st.global.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(y+r*64+j*2),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w):"memory");
  }else{
    uint4 a=x[src*64+j],b=x[src*64+j+32];
    y[r*64+j]=a;y[r*64+j+32]=b;
  }
}
extern "C" int run(uint4 const*x,int64_t const*ids,uint4*y,int n,int v,int threads,cudaStream_t st){
  if(!n||threads<32||threads%32||threads>1024||((uintptr_t(x)|uintptr_t(y))%32))return -1;
  int b=(n*(v<=2?64:32)+threads-1)/threads;
  #define CASE(V) case V: take_512<V><<<b,threads,0,st>>>(x,ids,y,n);break
  switch(v){ CASE(1); CASE(2); CASE(3); CASE(4); default:return -1;}
  return int(cudaGetLastError());
}
