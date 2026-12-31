![Plica — 在 DGX Spark 和 Jetson AGX Thor 上运行 MAGI-2 482B](docs/plica.svg)

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong><br>
  <a href="#快速开始">快速开始</a> · <a href="#性能实测">性能实测</a> ·
  <a href="#画质与资源开销">画质与资源开销</a> · <a href="#许可与商用">许可与商用</a>
</p>

**在 DGX Spark 或 Jetson AGX Thor 上用 MAGI-2 本地生成视频。** GPU 计算当前层时，Plica 从 NVMe 预读下一层。借助这种方式，128 GB 统一内存的 Thor 也能运行 482B 模型约 254 GiB 的 NVFP4 主干。

## 选择设备

以下为生成一条 **5.2 秒、896 × 512** 视频的实测耗时，格式为“分:秒”。

| 设备 | BF16 全算 | 可选加速 |
|---|---:|---:|
| [Spark 单机](#dgx-spark) | **14:18** | FP8 · 10:41 |
| [Spark 双机](#双机协同推理) | **07:59** | FP8 · 05:50–05:52 |
| [Thor 单机](#jetson-agx-thor) | **13:09** | TeaCache · 08:24 |

**Spark（GB10）** 输出带立体声的视频，从模型就绪开始计时。**Thor（T5000）** 输出静音视频，从冷启动计至 MP4 回读验证结束。两者使用不同提示词，详见[测试口径](#性能实测)。

两平台默认都执行 16 步全注意力。Spark 的 FP8 模式会改变计算精度。Thor 的 TeaCache 和 MagCache 复用前面步骤的结果，可能改变画面。

> **许可提示** · 本项目独立适配 MAGI-2，遵循 [MAGI 模型社区协议](LICENSE)。将 MAGI 材料或生成结果用于商业用途，须另获 Sand AI 书面授权。详见[许可与商用](#许可与商用)。

## 快速开始

准备 Arm64 Linux、Python 3.12 及开发头文件、支持 CUDA 的 PyTorch 和支持直接读盘的本地 NVMe 文件系统。双机部署时，两台设备分别准备环境。以下命令均从仓库根目录执行。

```bash
git clone https://github.com/omnimind-ai/plica.git
cd plica
```

**下载前先确认磁盘容量。** 单是模型文件，每台 Spark 需 306.76 GiB，Thor 需 305.72 GiB。另需给编译、下载缓存和输出留出空间。下面两条命令只读取本地清单，可在下载前运行。

```bash
python3 tools/download.py spark --dest tools/weights --dry-run
python3 tools/download.py thor --dest "$HOME/models" --dry-run
```

按设备选择下方一条部署路径。[下载工具](tools/download.py)固定各模型的修订版本，复用已有下载并核对文件大小。主干使用社区发布的 [NVFP4 权重](https://huggingface.co/mesmertech/MAGI-2-NVFP4)。Spark 还会从[上游模型仓库](https://huggingface.co/sand-ai/MAGI-2)取回适配器分片、索引和音频统计量。两种部署都无需下载完整 BF16 主干。

### DGX Spark

在独立环境中预装适配 GB10 的 PyTorch 和 torchvision，使用支持 `sm_121a` 的 CUDA 13 编译器。双机部署请先在**两端**完成下列步骤。

```bash
git clone https://github.com/SandAI-org/MAGI-2.git tools/upstream
git -C tools/upstream checkout --detach bb7cae9e853ea0e598c585470ec6cc4bbeffaffe
python -m pip install -r tools/requirements.txt
python -c 'import torch; assert torch.cuda.get_device_capability() == (12, 1)'
bash tools/build_norm.sh
bash tools/build_ext.sh
export PLICA_WEIGHTS="$PWD/tools/weights"
python tools/download.py spark --dest "$PLICA_WEIGHTS"
python tools/layout_test.py "$PLICA_WEIGHTS/nvfp4"
```

**生成第一条视频。** 第一行预览配置，不启动 CUDA。第二行生成[样例 0](tools/samples.json)，内容是陶艺师在工作室用普通话介绍自己烧制的茶杯。

```bash
python tools/run.py --sample 0 --output runs/studio --dry-run
python tools/run.py --sample 0 --output runs/studio
```

打开 **`runs/studio/output.mp4`** 查看成片。同目录还保存 `original.wav`、`results.jsonl`、逐帧图像数据和潜变量。每次运行都要指定新目录。

<details>
<summary><strong>启用 FP8、使用自定义提示词或复用已有安装</strong></summary>

运行加速档前，先确认当前 PyTorch 提供所需的 FP8 接口。

```bash
python -c 'from torch.nn.functional import scaled_mm, ScalingType'
python tools/run.py --precision fp8 --sample 0 --output runs/studio_fp8
```

- 单机 FP8 模式追加 `--tuned` 可控制读盘节奏并复用工作区。
- 将提示词作为新字符串追加到 [samples.json](tools/samples.json) 数组末尾，通过 `--sample` 指定从 0 开始的序号。
- 可设置 `PLICA_UPSTREAM` 指向已检出的指定版本源码，`PLICA_WEIGHTS` 指向权重目录。若找不到 `libcudart.so.13`，将 `PLICA_CUDART` 设为该库的绝对路径。

</details>

### 双机协同推理

Plica 按序列和专家拆分计算，两台设备通过 NCCL 通信。每台运行一个进程，代码版本、样例和精度要一致。两端设置相同的 `MASTER_ADDR`（首节点可达地址）和 `MASTER_PORT`（可用 TCP 端口），并按实际网络选择 NCCL 网卡。

**首节点**负责保存成片，输出为 `runs/leader/output.mp4`。

```bash
RANK=0 python tools/run.py --mode dual --sample 0 --output runs/leader
```

**第二节点**参与计算。准备好后，在两个终端同时启动。

```bash
RANK=1 python tools/run.py --mode dual --sample 0 --output runs/worker
```

如需 FP8，两端都加上 `--precision fp8`。要核对通信量和层数，将第二节点的 `results.jsonl`、`stream.jsonl` 复制到首节点的 `runs/leader/peer/`，再运行 `python tools/dual_report.py runs/leader`。

### Jetson AGX Thor

实测环境为 T5000 开发套件、L4T 38.4、CUDA 13.0、cuDNN 9.19、PyTorch 2.11.0+cu130。请使用提供 Arm64 CUDA 13 安装包的源，并准备 C++ 编译器、`flock` 和支持 libx264 的 PyAV。其他工具链配置见 [Thor 部署指南](thor/README.md)。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 -r thor/requirements.txt
source .venv/bin/activate
python -c 'import torch, av; assert torch.version.cuda == "13.0"; av.codec.Codec("libx264", "w")'
bash thor/prepare_toolchain.sh
bash thor/build_kernels.sh
python tools/download.py thor --dest "$HOME/models"
```

如果已有 CUDA 13，且 `CUTLASS_DIR` 已指向[指定版本的 CUTLASS](thor/kernels/cutlass_revision.txt)，可省略 `prepare_toolchain.sh`。

**生成第一条视频。** 默认提示词描绘一片红叶在灰墙前缓缓飘落。建议先跑完整 16 步，保留一份画质参照。

```bash
bash thor/generate.sh leaf_full --cache none
```

打开 **`thor/runs/leaf_full/silent.mp4`** 查看成片。相邻的 `result.json` 中，`status`、`actual_frames` 和 `total_s` 分别记录运行状态、实际帧数和端到端秒数。每次运行请使用新标签。

<details>
<summary><strong>首步验证、加速预览和自定义提示词</strong></summary>

第一条命令只验证首步并记录统计，后三条命令会生成视频。

```bash
bash thor/generate.sh smoke01 --prefix-steps 1
bash thor/generate.sh leaf_mid --cache teacache-mid
bash thor/generate.sh leaf_preview --cache magcache-preview
bash thor/generate.sh sail01 --prompt "A white sailboat crosses a still lake at sunrise." --seed 7
```

可通过 `--models-dir` 和 `--output-dir` 变更模型目录和输出目录。一份代码副本同时只运行一个生成任务。退出码 75 表示锁被占用。请保留 [finish.py](thor/runtime/finish.py) 供解码阶段使用。

</details>

## 性能实测

使用 540p 档，成片为 **896 × 512 像素、65 帧，播放帧率 12.5 FPS**。加速比按各设备配置自己的基线与 Plica 的 16 步 BF16 全算耗时计算。

| 设备 | 同配置基线 | Plica BF16 | 加速比 | Plica FP8 |
|---|---:|---:|---:|---:|
| Spark 单机 | 4,748 秒 | 858 秒 | **5.53×** | 641 秒 |
| Spark 双机 | 549.6 秒 | 478.8 秒 | **1.15×** | 350–352 秒 |
| Thor 单机 | 3,039.77 秒 | 789.17 秒 | **3.85×** | 未测 |

![各平台生成单条视频的耗时，每行按自身基线缩放](docs/speed.svg)

**Spark** 使用陶艺师中文样例，种子 42，保留 44.1 kHz 双声道。计时从模型就绪开始，双机在两端同步后开始，保存 MP4 和 WAV 后结束。启动和随后导出张量的时间不计入。可在 `results.jsonl` 中查找 `generated` 事件的 `total_s`。

**Thor** 使用红叶英文样例，种子 7，静音。计时覆盖进程冷启动、文本编码、去噪、分阶段 TurboVAED 解码、MP4 封装和逐帧回读验证。两次全算分别耗时 789.17 秒和 789.35 秒。

## 画质与资源开销

Thor 每命中一次缓存，就能跳过 40 层主干计算和对应读盘。红叶样例中，**`teacache-mid` 每条视频节省约 4 分 46 秒**，系统峰值内存增加约 14 GiB。更换提示词或种子后，建议先用 `none` 生成参照视频。

| Thor 档位 | 实算步数 | 耗时 | 读盘 | 系统峰值内存 | RGB8 MSE ↓ |
|---|---:|---:|---:|---:|---:|
| `none` | 16/16 | 789.17 秒 | 4.175 TB | 35.44 GiB | 0 |
| `magcache-quality` | 12/16 | 599.01 秒 | 3.131 TB | 49.11 GiB | 6.603 |
| `teacache-mid` | 10/16 | 503.53 秒 | 2.609 TB | 49.10 GiB | 9.270 |
| `magcache-sprint` | 8/16 | 408.07 秒 | 2.087 TB | 49.42 GiB | 17.709 |
| `magcache-draft` | 7/16 | 359.75 秒 | 1.826 TB | 49.16 GiB | 25.468 |
| `magcache-preview` | 6/16 | 311.67 秒 | 1.566 TB | 49.14 GiB | 31.351 |

![五种缓存档相对于全算版的逐帧 RGB8 均方误差](docs/quality.svg)

均方误差越低，解码后的像素越接近 `none`。预览档可能改变叶片轮廓和叶脉。这组数据仅覆盖一个提示词和种子。[Thor 实测明细](thor/README.md)中的 MSE 另以原始社区后端作为参照。

## 技术实现

- **Spark** 通过[双缓冲与预取](tools/direct.py)重叠读盘和计算。[双机加载器](tools/dual_load.py)在本地读取专家权重切片，通过 NCCL 交换其余数据。[FP8 扩展](tools/tc_ext.py)加速稠密层、专家层和注意力。
- **Thor** 从原始分片直接读取专家张量。[CUTLASS 算子](thor/kernels)将门控融合进分组矩阵乘。[分组查询注意力](thor/runtime/sinkexact.py)保留 attention sink。分阶段解码会在加载解码器前释放去噪阶段的 CUDA 上下文。

<details>
<summary><strong>运行 CPU 单测或提交可复现的问题</strong></summary>

以下单测只需 Python 标准库。

```bash
python -B -m unittest discover -s tests -v
python -B tools/dual_report_test.py -v
```

[提交问题](https://github.com/omnimind-ai/plica/issues)时，请提供设备、CUDA 和 PyTorch 版本、模型修订、运行档位、命令及首条错误信息。请先移除凭据、主机名、个人路径和私有提示词。

</details>

## 许可与商用

Plica 是独立适配项目。**Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.** MAGI 材料受 [MAGI 模型社区协议 v1.0](LICENSE) 约束。第三至第五节列出了商用、再分发及用于训练其他模型的限制，附件一规定了可接受用途。请保留 [NOTICE](NOTICE) 和各项第三方声明。

如需将 MAGI 材料或生成结果用于商业用途，请按协议第三节联系 Sand AI 的 **opensource@sand.ai**，另行取得书面商业许可。

### 上游项目与致谢

- 感谢 [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) 提供推理代码。Spark 单独加载该固定版本，在运行时接入流式加载、分布式执行与 CUDA/Triton 算子。
- Thor 从 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/c6e145620bb0196563171111b0220144d55d9bde) 提取后端。Plica 修改 [stream.py](thor/runtime/backend/stream.py) 支持残差复用，并新增独立的读盘、算子和解码流程。
- [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B)、[TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) 和 [εar-VAE](https://huggingface.co/earlab/EAR_VAE) 沿用各自许可。Wan、Turbo-VAED、diffusers 及音频组件的归属与许可全文见[第三方声明与 MIT 许可](thor/runtime/THIRD_PARTY_LICENSES.md)和 [Apache 2.0](thor/runtime/licenses/Apache-2.0.txt)。
- Plica 修改了 [CUTLASS 写回逻辑](thor/kernels/sm100_epilogue_array_nosmem.hpp)以融合门控，保留 NVIDIA 的 [BSD-3-Clause 声明](thor/kernels/LICENSE.txt)。MagCache 与 TeaCache 的判据按 MAGI-2 的 16 步调度独立适配，原项目与固定修订见[来源清单](thor/docs/SOURCES.md)。
