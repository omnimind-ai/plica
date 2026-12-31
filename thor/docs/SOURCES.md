# 开源来源与适配说明（Jetson AGX Thor）

- **MAGI-2 模型与社区 NVFP4 权重**：[SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) 与社区量化权重 [mesmertech/MAGI-2-NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4/tree/9987fde3eb6b77e35174e0821530b846ce5a23ee)。
- **流式推理后端**：基于 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/c6e145620bb0196563171111b0220144d55d9bde) 剥离的独立 PyTorch 流式推理后端，新增 Thor `sm_110a` CUTLASS/CUDA 算子、双缓冲直读与分阶段解码。
- **CUTLASS（BSD-3-Clause）**：`thor/kernels/sm100_epilogue_array_nosmem.hpp` 基于 [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)（commit `c01754ffdfe8dfb16b5e26b73ffea8028f687a55`，见 `thor/kernels/LICENSE.txt`）特化适配 `sm_110a` 门控融合写回。
- **MagCache**：借鉴 [Zehong-Ma/MagCache](https://github.com/Zehong-Ma/MagCache/blob/df81cb181776c2c61477c08e1d21f87fda1cd938/MagCache4Wan2.1/magcache_generate.py) 的残差 L2 范数比累计判据，面向 MAGI-2 16 步 Euler 调度独立适配。
- **TeaCache**：借鉴 [ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache/blob/7c10efc4702c6b619f47805f7abe4a7a08085aa0/TeaCache4Wan2.1/teacache_generate.py) 的时间嵌入 L1 变化多项式估计判据，面向 MAGI-2 16 步独立校准。

所有预设参数均在固定 540p（896×512）65 帧 16 步英文红叶用例上一次性校准，默认入口 `--cache none` 不启用任何跳步缓存；跳步档为显式可选项，命中时跳过整步 40 层计算与 SSD 读盘。

流式后端随附的 [LICENSE](../runtime/LICENSE)、[NOTICE](../runtime/NOTICE)、[第三方声明](../runtime/THIRD_PARTY_LICENSES.md) 及 [Apache 2.0 文本](../runtime/licenses/Apache-2.0.txt) 来自上述 ComfyUI-MAGI2Wrapper 修订，对应 runtime 下的后端。CUTLASS 声明见 [kernels/LICENSE.txt](../kernels/LICENSE.txt)。
