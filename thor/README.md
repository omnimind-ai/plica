# Plica · Jetson AGX Thor（T5000 / SM110）单机推理与优化

面向 **NVIDIA Jetson AGX Thor Developer Kit（Jetson T5000 模组，SM110，128 GB / 122.82 GiB 统一内存，NVMe SSD）** 的 MAGI-2 482B NVFP4 单机独立推理方案。

## 关键优化机制

1. **严格无损全算底座（50 分 40 秒 → 13 分 09 秒，3.85× 提速）**：
   - 482B 主干（约 254 GiB，超出板端统一内存）采用 4 线程 16 MiB 双缓冲按原始 safetensors 偏移直读专家权重，CUDA 处理未对齐地址，常规参数注册映射；
   - 基于 CUTLASS 4.x（`sm_110a`）自编融合门控/SwiGLU 分组矩阵乘、64 专家分组乘、cuBLASLt 调优与按专家序确定性 FP32 累加（同档复跑潜变量与 MP4 逐字节一致）；
   - 注意力采用 PyTorch cuDNN GQA（完整保留 attention sink）；
   - 去噪完成后经 `os.execv` 重建干净 CUDA 上下文并以 4 线程运行 TurboVAED 分阶段解码，避免去噪后显存碎片拖慢解码。
2. **可选免训练跳步缓存（→ 8 分 24 秒 / 6 分 48 秒 / 5 分 12 秒）**：
   - 默认 `--cache none` 执行严格 16/16 全算；
   - 显式开启 `--cache teacache-mid` 或 `--cache magcache-*` 时，复用缓存的 Transformer 残差并直接跳过对应步的 40 层计算与 SSD 读盘（命中步进程读盘增量为 0）。

## 实测结果（Thor T5000 单机，540p 896×512 · 65 帧 · 12.5 FPS · 16 步 · 静音）

固定英文红叶用例（`A red leaf drifts slowly down in front of a gray wall. Static camera. Silence.`，`seed=7`），独立冷启进程端到端计时（含冷启动、文本编码、去噪、分阶段 VAE 解码、MP4 封装与 65 帧回读校验），以下各开放档均经双轮独立复验、同档逐字节一致：

| 档位（`--cache`） | 主干实算 / 跳过 | 端到端实测 | 读盘 TB | 系统峰值 GiB | 对原版 RGB8 MSE | 红叶 IoU / 质心偏移 | 定位 |
|---|---:|---|---:|---:|---:|---|---|
| 原始社区基线 | 16 / 0 | 50 分 39.77 秒 | 4.131 | 16.86 | 0.00 | — | 初始基线 |
| **`none`（默认无损）** | 16 / 0 | **13 分 09.17 秒** / 13:09.35 | 4.175 | 35.44 | 5.09 | 1.000 / 0.00 px | 默认全算（3.85×） |
| `magcache-quality` | 12 / 4 | 9 分 59.01 秒 / 9:59.24 | 3.131 | 49.11 | 7.13 | 0.948 / 0.63 px | 保真（<10 分钟） |
| **`teacache-mid`（推荐）** | 10 / 6 | **8 分 23.53 秒** / 8:23.93 | 2.609 | 49.10 | 8.93 | 0.929 / 1.08 px | 有损均衡档 |
| `magcache-sprint` | 8 / 8 | 6 分 48.07 秒 / 6:47.43 | 2.087 | 49.42 | 17.38 | 0.921 / 1.34 px | 快速档 |
| `magcache-draft` | 7 / 9 | 5 分 59.75 秒 / 6:00.20 | 1.826 | 49.16 | 24.57 | 0.885 / 2.57 px | 草稿档 |
| `magcache-preview` | 6 / 10 | **5 分 11.67 秒** / 5:12.15 | 1.566 | 49.14 | 29.77 | 0.873 / 2.68 px | 稍微有损预览档 |

### 固定样例的画质对照

![红叶样例各档相对全算版的逐帧 RGB8 MSE](../docs/quality.svg)

## 环境准备与编译

在仓库根目录执行。验收环境为 Jetson AGX Thor、L4T 38.4、Linux aarch64、Python 3.12、CUDA 13.0、PyTorch 2.11.0+cu130、Triton 3.6、cuDNN 9.19 与支持 libx264 的 PyAV。需要 gcc、g++、Python 开发头、Git 和 flock。Triton 首次运行需编译，只有 Python 解释器不足以替代 Python.h。若开发头解包在用户目录，将对应 Python 和架构头的搜索路径加入 CPATH。

使用 uv 的示例在仓库根目录创建独立环境。请使用能提供 aarch64 CUDA 13.0 轮子的索引。若已有合适环境，可设置 PYTHON 为该解释器的绝对路径。脚本依次选择 PYTHON、仓库根目录的 .venv、PATH 中的 python3。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 -r thor/requirements.txt
.venv/bin/python -c 'import torch,av,transformers; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_capability(),av.codec.Codec("libx264","w")); assert torch.version.cuda=="13.0" and transformers.__version__=="5.17.0"'
```

[运行时依赖](requirements.txt) 包含文本编码器硬性要求的 transformers 5.17.0。辅助工具链脚本需要 uv 或 python3 的 pip、GitHub 和包源访问。无系统 g++ 时还需要 Ubuntu 24.04 arm64 对应的 gcc-13、apt 索引和脚本所列版本的开发包。预备好工具链时可直接设置 THOR_TOOLCHAIN_DIR 指向含 tool、deps、host 和 cutlass 的目录，略过下载。也可单独导出 CUTLASS_DIR 指向 [指定修订](kernels/cutlass_revision.txt)，须包含 include 和 tools/util/include。已有 CUDA 时可指定 NVCC、HOST_CXX、CUDA_PKG 和 CUDA_LIB。

使用激活后的环境运行 `python tools/download.py thor --dest "$HOME/models"` 可准备下列固定修订。

模型目录（默认 `~/models`，可用 `--models-dir` 指定）需包含：
- `MAGI-2-NVFP4/`（社区量化 `mesmertech/MAGI-2-NVFP4` rev `9987fde3`）
- `text_encoder/`（[Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9)）
- `turbo_vae/`（[sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b)）

编译 `sm_110a` 算子（若板上未系统安装 CUDA 13.0 `nvcc` 或 CUTLASS，先执行可选的 `prepare_toolchain.sh`）：

```bash
# 如需无 sudo 用户态构建工具链与 CUTLASS（可选）
bash thor/prepare_toolchain.sh

# 编译全部 8 个 sm_110a 动态库到 thor/runtime/
bash thor/build_kernels.sh
```

## 运行

```bash
# 严格无损默认档（16/16 全算，~13 分 09 秒）
bash thor/generate.sh full01

# 有损均衡档（TeaCache 10/16 实算，~8 分 24 秒）
bash thor/generate.sh mid01 --cache teacache-mid

# 快速档（MagCache 8/16 实算，~6 分 48 秒）
bash thor/generate.sh fast01 --cache magcache-sprint

# 稍微有损预览档（MagCache 6/16 实算，~5 分 12 秒）
bash thor/generate.sh preview01 --cache magcache-preview
```

输出文件位于 `thor/runs/<run_label>/silent.mp4` 及 `result.json`。更多上游开源许可与适配边界见 [docs/SOURCES.md](docs/SOURCES.md)。


## 验收边界

每次使用新的运行名，须匹配 `^[a-z][a-z0-9_]+$`。每份代码副本有独立的 `thor/run.lock`，并发返回 75，同名输出返回 1。锁不跨副本。先试一轮可传 `--prefix-steps 1`，此时只有统计，无解码成片。完整请求在同一进程中切换至 `runtime/finish.py`，不能搬走该文件。使用 `--output-dir` 可指定输出根目录。记录中的模型修订是预期值，应在部署时另行核对权重。

表中 RGB8 MSE 以最初的社区后端为参照，红叶 IoU 和质心以本表 none 为参照。无损指完整执行并复现固定优化版。只在该英文提示词与种子上校准和验证过复用质量。更换 `--prompt` 或 `--seed` 后请与 none 重做对照。保真档的 10 分钟余量不足 1 秒，不能保证不同负载和冷缓存下的耗时。
