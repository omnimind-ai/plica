// Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// BF16 specialization based on CUTLASS 75_blackwell_grouped_gemm. Device-resident group sizes.
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using cute::Shape; using cute::_1; using cute::_256; using cute::_128; using cute::_64;
using E=cutlass::bfloat16_t;
using P=cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
using R=cutlass::layout::RowMajor;
using C=cutlass::layout::ColumnMajor;
using Arch=cutlass::arch::Sm100;
using Op=cutlass::arch::OpClassTensorOp;
using Tile=Shape<_128,_128,_128>;
using Cluster=Shape<cute::Int<1>,cute::Int<2>,_1>;
using Epi=typename cutlass::epilogue::collective::CollectiveBuilder<Arch,Op,Tile,Cluster,
  cutlass::epilogue::collective::EpilogueTileAuto,float,float,void,R*,8,E,R*,8,
  cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>::CollectiveOp;
using Main=typename cutlass::gemm::collective::CollectiveBuilder<Arch,Op,E,R*,8,E,C*,8,float,Tile,Cluster,
  cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epi::SharedStorage)>,
  cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmSm100>::CollectiveOp;
using Kernel=cutlass::gemm::kernel::GemmUniversal<P,Main,Epi>;
using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
struct Meta {
 P::UnderlyingProblemShape dims[64];
 E const *pa[64], *pb[64];
 E *pd[64];
 Kernel::InternalStrideA sa[64];
 Kernel::InternalStrideB sb[64];
 Kernel::InternalStrideD sd[64];
};
static_assert(sizeof(Meta)<16384);
__global__ void setup(Meta *meta,const int *ends,E const*x,E const*w,E*y,int n,int k,int count,int cut){
 int i=threadIdx.x;
 if(i>=count)return;
 int start=i==0?0:ends[i-1], m=ends[i]-start;
 meta->dims[i]={m<=cut ? 0 : m,n,k};
 meta->pa[i]=x+start*k;
 meta->pb[i]=w+i*k*n;
 meta->pd[i]=y+start*(n);
 meta->sa[i]=cutlass::make_cute_packed_stride(Kernel::InternalStrideA{}, {m,k,1});
 meta->sb[i]=cutlass::make_cute_packed_stride(Kernel::InternalStrideB{}, {n,k,1});
 meta->sd[i]=cutlass::make_cute_packed_stride(Kernel::InternalStrideD{}, {m,n,1});
}
extern "C" int run(E const *x,E const *w,E *y,int const *ends,char *buffer,int n,int k,int groups,int sms,int raster,int swizzle,cudaStream_t st){
 if(n!=512 || k!=2048 || groups>64 || groups<=0) return -1;
 int cut=swizzle>>8; swizzle=swizzle&255;
 auto *d=reinterpret_cast<Meta*>(buffer);
 setup<<<1,64,0,st>>>(d,ends,x,w,y,n,k,groups,cut);
 cutlass::KernelHardwareInfo hw{};
 hw.device_id=0;hw.sm_count=sms;
 typename Kernel::TileSchedulerArguments scheduler{};
 using Raster=decltype(scheduler.raster_order);
 if(raster==1)scheduler.raster_order=Raster::AlongM;
 if(raster==2)scheduler.raster_order=Raster::AlongN;
 scheduler.max_swizzle_size=swizzle;
 Gemm::Arguments a{cutlass::gemm::GemmUniversalMode::kGrouped,{groups,d->dims,nullptr},
    {d->pa,d->sa,d->pb,d->sb},{{},nullptr,d->sd,d->pd,d->sd},hw,scheduler};
 a.epilogue.thread.alpha=1.0f;
 if(Gemm::get_workspace_size(a)>16*1024*1024-16384)return -2;
 Gemm op;
 auto code=op.initialize(a,buffer+16384,st);
 if(code!=cutlass::Status::kSuccess)return 100+int(code);
 return int(op.run(st));
}
