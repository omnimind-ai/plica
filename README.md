![Plica — MAGI-2 482B video inference on DGX Spark and Jetson AGX Thor](docs/plica.svg)

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a><br>
  <a href="#quickstart">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quality">Quality</a> · <a href="#licensing">Licensing</a>
</p>

**Run MAGI-2 locally on DGX Spark or Jetson AGX Thor.** Plica reads the next layer from NVMe while the GPU computes the current one. This lets a 128 GB Thor run the 482B model with a roughly 254 GiB NVFP4 backbone.

## Choose your system

Time to generate a **5.2-second video** at 896 × 512. Times are rounded to the nearest second (min:sec).

| System | BF16 | Faster option |
|---|---:|---:|
| [1 × Spark](#dgx-spark) | **14:18** | FP8 · 10:41 |
| [2 × Spark](#two-sparks) | **07:59** | FP8 · 05:50–05:52 |
| [1 × Thor](#jetson-agx-thor) | **13:09** | TeaCache · 08:24 |

**Spark (GB10)** generates video with stereo audio, timed after setup. **Thor (T5000)** generates silent video, timed from cold start through MP4 verification. The prompts differ. [Benchmark details](#benchmarks)

Both platforms default to 16 full denoising steps with full attention. FP8 changes arithmetic precision. TeaCache and MagCache reuse earlier results and can change the image.

> **License** · This independent implementation uses the [MAGI Model Community License](LICENSE). Commercial use of MAGI materials or outputs requires separate written authorization from Sand AI. [Licensing details](#licensing)

## Quickstart

Use Linux on Arm64, Python 3.12 with development headers, a CUDA-enabled PyTorch build and local NVMe storage with direct I/O support. Set up each node separately. Run commands from the repository root.

```bash
git clone https://github.com/omnimind-ai/plica.git
cd plica
```

**Check storage before downloading.** The model files alone take 306.76 GiB per Spark or 305.72 GiB on Thor. Leave space for compilation, download caches and outputs. These commands read the local manifests without downloading anything.

```bash
python3 tools/download.py spark --dest tools/weights --dry-run
python3 tools/download.py thor --dest "$HOME/models" --dry-run
```

Choose one setup below. The [downloader](tools/download.py) pins each model revision, reuses existing downloads and checks file sizes. The backbone comes from the community [NVFP4 release](https://huggingface.co/mesmertech/MAGI-2-NVFP4). Spark also uses the [upstream adapter shard, index and audio statistics](https://huggingface.co/sand-ai/MAGI-2). Neither setup needs the full BF16 checkpoint.

### DGX Spark

Start in an isolated Python environment with PyTorch and torchvision built for GB10. Use CUDA 13 with an `nvcc` that supports `sm_121a`. For two nodes, complete this setup on **both** before starting either worker.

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

**First video.** The first command previews the configuration without starting CUDA. The second generates [sample 0](tools/samples.json), a potter speaking Mandarin in a studio.

```bash
python tools/run.py --sample 0 --output runs/studio --dry-run
python tools/run.py --sample 0 --output runs/studio
```

Open **`runs/studio/output.mp4`**. The same folder contains `original.wav`, `results.jsonl`, frames and latents. Use a fresh output path for every run.

<details>
<summary><strong>FP8, custom prompts and existing installations</strong></summary>

Check that PyTorch exposes the FP8 API before running the faster preset.

```bash
python -c 'from torch.nn.functional import scaled_mm, ScalingType'
python tools/run.py --precision fp8 --sample 0 --output runs/studio_fp8
```

- Add `--tuned` on a single Spark with FP8 to pace reads and reuse workspace memory.
- Append a prompt to the JSON array in [samples.json](tools/samples.json), then pass its zero-based index to `--sample`.
- Set `PLICA_UPSTREAM` to an existing checkout at the pinned revision and `PLICA_WEIGHTS` to your model directory. If the loader cannot find `libcudart.so.13`, set `PLICA_CUDART` to its absolute path.

</details>

### Two Sparks

Plica partitions the sequence and experts across two NCCL workers. Use one process per node, with matching code, sample and precision. Set the same `MASTER_ADDR` (reachable address of rank 0) and `MASTER_PORT` (available TCP port) in both shells. Select the appropriate NCCL interfaces for your network.

**Rank 0** saves the video to `runs/leader/output.mp4`.

```bash
RANK=0 python tools/run.py --mode dual --sample 0 --output runs/leader
```

**Rank 1** joins from the second machine. Start both workers together.

```bash
RANK=1 python tools/run.py --mode dual --sample 0 --output runs/worker
```

For FP8, add `--precision fp8` on both nodes. To audit the run, copy the worker's `results.jsonl` and `stream.jsonl` into `runs/leader/peer/` on rank 0, then run `python tools/dual_report.py runs/leader`.

### Jetson AGX Thor

Tested on the T5000 developer kit with L4T 38.4, CUDA 13.0, cuDNN 9.19 and PyTorch 2.11.0+cu130. Use a package index that provides CUDA 13 wheels for Arm64. You also need a C++ compiler, `flock` and PyAV with libx264. See the [Thor guide in Chinese](thor/README.md) for alternative toolchains.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 -r thor/requirements.txt
source .venv/bin/activate
python -c 'import torch, av; assert torch.version.cuda == "13.0"; av.codec.Codec("libx264", "w")'
bash thor/prepare_toolchain.sh
bash thor/build_kernels.sh
python tools/download.py thor --dest "$HOME/models"
```

Skip `prepare_toolchain.sh` if you already have CUDA 13 and set `CUTLASS_DIR` to the [pinned CUTLASS checkout](thor/kernels/cutlass_revision.txt).

**First video.** The default prompt follows a red leaf drifting down a gray wall. Start with the full 16 steps.

```bash
bash thor/generate.sh leaf_full --cache none
```

Open **`thor/runs/leaf_full/silent.mp4`**. Check `status`, `actual_frames` and `total_s` in the adjacent `result.json`. Use a new label for each run.

<details>
<summary><strong>One-step check, custom prompts and faster previews</strong></summary>

The one-step check writes statistics only. The other examples produce videos.

```bash
bash thor/generate.sh smoke01 --prefix-steps 1
bash thor/generate.sh leaf_mid --cache teacache-mid
bash thor/generate.sh leaf_preview --cache magcache-preview
bash thor/generate.sh sail01 --prompt "A white sailboat crosses a still lake at sunrise." --seed 7
```

Use `--models-dir` and `--output-dir` to change the default paths. Each checkout runs one generation at a time. Exit code 75 means the lock is held. Keep [finish.py](thor/runtime/finish.py) in place for the decoding stage.

</details>

## Benchmarks

Each run produced **896 × 512 pixels · 65 frames · 12.5 FPS playback** using the 540p preset. The speedup column compares each device configuration with its own baseline, using the 16-step BF16 path.

| Setup | Baseline | Plica BF16 | Speedup | Plica FP8 |
|---|---:|---:|---:|---:|
| One Spark | 4,748 s | 858 s | **5.53×** | 641 s |
| Two Sparks | 549.6 s | 478.8 s | **1.15×** | 350–352 s |
| One Thor | 3,039.77 s | 789.17 s | **3.85×** | Untested |

![Time per clip, with each row scaled to its own baseline](docs/speed.svg)

**Spark** uses the Mandarin pottery prompt, seed 42 and 44.1 kHz stereo audio. Timing starts at model readiness, after the barrier for two nodes, and ends after saving MP4 and WAV. Startup and subsequent tensor exports are excluded. Look for `total_s` in the `generated` event in `results.jsonl`.

**Thor** uses seed 7 and a silent prompt. Timing includes process startup, text encoding, denoising, staged TurboVAED decoding, MP4 export and verification of every frame. The two full runs took 789.17 and 789.35 seconds.

## Quality

On Thor, each cache hit skips 40 transformer layers and their disk reads. On the red leaf example, **`teacache-mid` saved 4m 46s** per clip and used about 14 GiB more peak system memory. Start with `none` when changing the prompt or seed.

| Thor preset | Full steps | Time | Disk reads | Peak system RAM | RGB8 MSE ↓ |
|---|---:|---:|---:|---:|---:|
| `none` | 16/16 | 789.17 s | 4.175 TB | 35.44 GiB | 0 |
| `magcache-quality` | 12/16 | 599.01 s | 3.131 TB | 49.11 GiB | 6.603 |
| `teacache-mid` | 10/16 | 503.53 s | 2.609 TB | 49.10 GiB | 9.270 |
| `magcache-sprint` | 8/16 | 408.07 s | 2.087 TB | 49.42 GiB | 17.709 |
| `magcache-draft` | 7/16 | 359.75 s | 1.826 TB | 49.16 GiB | 25.468 |
| `magcache-preview` | 6/16 | 311.67 s | 1.566 TB | 49.14 GiB | 31.351 |

![Frame-by-frame RGB8 mean squared error for five cache presets against full compute](docs/quality.svg)

Lower error means the decoded pixels are closer to `none`. In the preview preset, leaf edges and veins can change. These results cover one prompt and seed. The [detailed Thor table](thor/README.md) uses the original community backend as its MSE reference.

## Engineering notes

- **Spark** overlaps reads with computation through [double buffering and prefetch](tools/direct.py). The [two-node loader](tools/dual_load.py) reads local slices of expert weights and transfers missing data over NCCL. The [FP8 extension](tools/tc_ext.py) accelerates dense layers, experts and attention.
- **Thor** reads expert tensors directly from the original shards. [CUTLASS kernels](thor/kernels) fuse gating into grouped matrix multiplication. [Grouped-query attention](thor/runtime/sinkexact.py) retains the attention sink. Staged decoding releases the denoiser's CUDA context before loading the decoder.

<details>
<summary><strong>Run CPU tests or report a reproducible issue</strong></summary>

The unit tests use only the Python standard library.

```bash
python -B -m unittest discover -s tests -v
python -B tools/dual_report_test.py -v
```

When [reporting an issue](https://github.com/omnimind-ai/plica/issues), include the hardware, CUDA and PyTorch versions, model revisions, preset, command and first error. Redact credentials, machine names, paths and private prompts.

</details>

## Licensing

Plica is an independent implementation. **Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.** The MAGI materials are governed by the [MAGI Model Community License Agreement v1.0](LICENSE). Review the restrictions on commercial use, redistribution and training other models in Sections III–V and the acceptable use policy in Annex 1. Retain the [NOTICE](NOTICE) and applicable third-party notices.

For commercial use of MAGI materials or output, contact Sand AI at **opensource@sand.ai** for a separate written license as described in Section III.

### Upstream projects

- [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) supplies the inference code. Spark loads that revision separately and integrates streaming, distributed execution and CUDA/Triton kernels at runtime.
- Thor adapts [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/c6e145620bb0196563171111b0220144d55d9bde). Plica modifies [stream.py](thor/runtime/backend/stream.py) for residual reuse and adds independent I/O, kernels and decoding.
- [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), [TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) and [εar-VAE](https://huggingface.co/earlab/EAR_VAE) retain their own terms. See [third-party credits and MIT notices](thor/runtime/THIRD_PARTY_LICENSES.md) and [Apache 2.0](thor/runtime/licenses/Apache-2.0.txt) for Wan, Turbo-VAED, diffusers and audio components.
- Plica modifies the [CUTLASS epilogue](thor/kernels/sm100_epilogue_array_nosmem.hpp) for fused gating under [BSD-3-Clause](thor/kernels/LICENSE.txt). The [source list](thor/docs/SOURCES.md) credits MagCache and TeaCache and links the algorithms adapted to MAGI-2's 16-step schedule.
