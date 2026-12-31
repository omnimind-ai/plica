"""Launch one local worker for single-node or two-node DGX Spark inference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMON = "act,decode,stage,post,pre,ordered,double,"
SINGLE = COMMON + (
    "mapped,wrap,keep22d,nosync,pre6144,shared,cudanorm,unpack_cs,rms_cu,"
    "qkv_pack,mhc_fast1,route_cu,gmoe8,fast_te"
)
DUAL = COMMON + (
    "keep9,overlap,tiled,split8192,mapped,fusedattn,local33,tile1024,pre6144,"
    "shared,serialcomm,window,replica31,fusegate,cudanorm,batchrows,fastwin,"
    "wrap,keep22d,nosync,unpack_cs,rms_cu,rot_cu,qkv_pack,mhc_fast1,route_cu,gmoe8,fast_te"
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "dual"), default="single")
    parser.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--tuned", action="store_true", help="Single-node FP8 I/O pacing and workspace reuse")
    samples = json.loads((ROOT / "samples.json").read_text())
    parser.add_argument("--sample", type=int, choices=range(len(samples)), default=0)
    parser.add_argument("--output", type=Path, required=True, help="New directory on this node")
    parser.add_argument("--dry-run", action="store_true", help="Show settings without creating files or starting CUDA")
    args = parser.parse_args(argv)
    dual = args.mode == "dual"
    env = os.environ.copy()
    features = DUAL if dual else SINGLE
    if args.precision == "fp8":
        features += ",fp8_dense,w4a8_moe,fp8_attn"
        if not dual:
            features += ",partial_down"
    if args.tuned:
        if dual or args.precision != "fp8":
            parser.error("--tuned requires single-node FP8")
        features += ",paced_io,reuse_ws"
    if dual:
        port = env.get("MASTER_PORT", "")
        if env.get("RANK") not in ("0", "1") or not env.get("MASTER_ADDR", "").strip():
            parser.error("Set RANK to 0 or 1 and MASTER_ADDR to the address of rank 0")
        if not (port.isascii() and port.isdecimal() and len(port) <= 5 and 1 <= int(port) <= 65535):
            parser.error("Set MASTER_PORT to a valid TCP port")
        env.update(LOCAL_RANK="0", WORLD_SIZE="2")
        env.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")
    else:
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            env.pop(key, None)
    for key in ("PLICA_UPSTREAM", "PLICA_WEIGHTS", "PLICA_CUDART"):
        if env.get(key):
            env[key] = str(Path(env[key]).expanduser().resolve())
    env.update(FEATURES=features, SAMPLE=str(args.sample), HF_HUB_OFFLINE="1",
               TORCH_COMPILE_DISABLE="1", STEPS="16", SECONDS_REQUEST="5",
               RESOLUTION="540p", FPS="12.5")
    env.setdefault("OMP_NUM_THREADS", "4")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("Output directory already exists")
    worker = ROOT / ("dual.py" if dual else "fast.py")
    if args.dry_run:
        print(json.dumps(dict(worker=worker.name, rank=env.get("RANK"), features=features,
                              sample=args.sample, output=str(output)), indent=2))
        return
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    subprocess.run([sys.executable, "-Bu", str(worker)], env=env, cwd=output, check=True)


if __name__ == "__main__":
    main()
