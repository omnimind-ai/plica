// cuBLASLt plans for row-major Y = X @ W.T ; no TF32, no reduction in BF16.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
struct Plan {
 cublasLtHandle_t handle=nullptr;
 cublasLtMatmulDesc_t mat=nullptr;
 cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
 cublasLtMatmulPreference_t pref=nullptr;
 cublasLtMatmulHeuristicResult_t choices[96]{};
 size_t bytes=0;
 int nchoices=0;
 ~Plan(){
  if(a)cublasLtMatrixLayoutDestroy(a);
  if(b)cublasLtMatrixLayoutDestroy(b);
  if(c)cublasLtMatrixLayoutDestroy(c);
  if(mat)cublasLtMatmulDescDestroy(mat);
  if(pref)cublasLtMatmulPreferenceDestroy(pref);
  if(handle)cublasLtDestroy(handle);
 }
};
#define TRY(expr) do{auto code=(expr); if(code!=CUBLAS_STATUS_SUCCESS)return -100*__LINE__-int(code);}while(0)
extern "C" int create(Plan** dst,int m,int n,int k,int fp32,int limit,int mb){
 if(limit<1 || limit>96) return -1;
 *dst=new Plan; auto& p=**dst;
 p.bytes=size_t(mb)*1024*1024;
 auto dtype=fp32?CUDA_R_32F:CUDA_R_16BF;
 TRY(cublasLtCreate(&p.handle));
 TRY(cublasLtMatmulDescCreate(&p.mat,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 cublasOperation_t trans=CUBLAS_OP_T;
 TRY(cublasLtMatmulDescSetAttribute(p.mat,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
 TRY(cublasLtMatrixLayoutCreate(&p.a,dtype,k,n,k));
 TRY(cublasLtMatrixLayoutCreate(&p.b,dtype,k,m,k));
 TRY(cublasLtMatrixLayoutCreate(&p.c,dtype,n,m,n));
 TRY(cublasLtMatmulPreferenceCreate(&p.pref));
 TRY(cublasLtMatmulPreferenceSetAttribute(p.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&p.bytes,sizeof(p.bytes)));
 uint32_t mask=CUBLASLT_REDUCTION_SCHEME_NONE;
 TRY(cublasLtMatmulPreferenceSetAttribute(p.pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,&mask,sizeof(mask)));
 TRY(cublasLtMatmulAlgoGetHeuristic(p.handle,p.mat,p.a,p.b,p.c,p.c,p.pref,limit,p.choices,&p.nchoices));
 return p.nchoices;
}
extern "C" void destroy(Plan *p){delete p;}
extern "C" int info(Plan* p,int i,int *vals){
 if(i<0 || i>=p->nchoices)return -1;
 auto &r=p->choices[i];
 int j=0;
 for(auto name:{CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID}){
   size_t actual;
   vals[j]=-1;
   cublasLtMatmulAlgoConfigGetAttribute(&r.algo,name,vals+j,sizeof(int),&actual);
   j++;
 }
 vals[j++]=int(r.workspaceSize);
 vals[j++]=int(r.state);
 return j;
}
extern "C" int run(Plan* p,int i,const void*x,const void*w,void*y,void*workspace,cudaStream_t st){
 if(i<0 || i>=p->nchoices)return -1;
 float alpha=1.f,beta=0.f;
 return int(cublasLtMatmul(p->handle,p->mat,&alpha,w,p->a,x,p->b,&beta,y,p->c,y,p->c,&p->choices[i].algo,workspace,p->bytes,st));
}
