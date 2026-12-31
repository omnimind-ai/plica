"""One CUDA device per node. The launcher supplies the NCCL environment."""
from datetime import timedelta

import torch.distributed as dist
from runtime import emit, t


if __name__ == "__main__":
    t.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=t.device("cuda:0"), timeout=timedelta(minutes=3))
    try:
        emit("joined", rank=dist.get_rank(), torch=t.__version__, nccl=t.cuda.nccl.version())
        from dual_model import execute
        execute()
        dist.barrier()
        t.cuda.synchronize()
        emit("end")
    finally:
        dist.destroy_process_group()
