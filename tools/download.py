"""Fetch the pinned public files for one platform, or print their total size."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "nvfp4": ("mesmertech/MAGI-2-NVFP4", "9987fde3eb6b77e35174e0821530b846ce5a23ee"),
    "base": ("sand-ai/MAGI-2", "43a3c128df8df62625dde2742306ce401c3cef34"),
    "text_encoder": ("Qwen/Qwen3.5-27B", "81a287ca484a5e71148f5beb7f367bb5286d70f9"),
    "turbo_vae": ("sand-ai/MAGI-2-TurboVAED", "e71461270f40d2d3f0105961213ba959e06d668b"),
    "ear_vae": ("earlab/EAR_VAE", "5950873f1bca6d105fb873af8b68f43b05380093"),
}


def plan(platform):
    for manifest in ("aux.json", "nvfp4.json"):
        for item in json.loads((ROOT / manifest).read_text()):
            group = item["group"]
            directory = group
            if platform == "thor":
                if group in ("base", "ear_vae"):
                    continue
                if group == "nvfp4":
                    directory = "MAGI-2-NVFP4"
            repo, revision = SOURCES[group]
            yield repo, revision, directory, item["file"], item["size"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("spark", "thor"))
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    files = list(plan(args.platform))
    print(f"{len(files)} files, {sum(row[-1] for row in files) / 2**30:.2f} GiB", flush=True)
    if args.dry_run:
        return
    from huggingface_hub import hf_hub_download
    for repo, revision, directory, filename, size in files:
        folder = args.dest.expanduser() / directory
        path = hf_hub_download(repo, filename, revision=revision, local_dir=folder)
        if Path(path).stat().st_size != size:
            raise IOError(f"Size mismatch for {filename}")


if __name__ == "__main__":
    main()
