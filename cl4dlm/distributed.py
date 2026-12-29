"""Manual synchronization of trainable tensors, without a DDP/FSDP wrapper."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def setup(cpu=False, timeout_minutes=None):
    """Set one device per rank; override the default 30-minute timeout via env.

    Independent, uneven-length inference jobs may need longer waits at the
    final barrier. Training keeps the original default unless overridden.
    """
    if timeout_minutes is None:
        timeout_minutes = int(os.environ.get("CL4DLM_DIST_TIMEOUT_MINUTES", "30"))
    if not 1 <= timeout_minutes <= 1440:
        raise ValueError("Distributed timeout must be between 1 and 1440 minutes")
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < world:
        raise ValueError("Invalid distributed rank/world size")
    if cpu:
        device, backend = torch.device("cpu"), "gloo"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; use cpu=True only for tests")
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend, timeout=timedelta(minutes=timeout_minutes))
    return rank, world, device


def active():
    """Whether a process group is initialized."""
    return dist.is_available() and dist.is_initialized()


def broadcast_trainable(named_parameters):
    """Validate a captured trainable-only schema, then broadcast each tensor."""
    named = sorted(named_parameters, key=lambda item: item[0])
    if active():
        schema = [(n, list(p.shape), str(p.dtype)) for n, p in named]
        schemas = [None] * dist.get_world_size()
        dist.all_gather_object(schemas, schema)
        if any(s != schema for s in schemas):
            raise RuntimeError("Trainable parameter schemas differ across ranks")
    if not named:
        raise ValueError("No trainable parameters were provided")
    if len({name for name, _ in named}) != len(named):
        raise ValueError("Trainable parameter names must be unique")
    with torch.no_grad():
        for _, parameter in named:
            if active():
                dist.broadcast(parameter, src=0)


def average_gradients(named_parameters):
    """Average accumulated grads; return False on any nonfinite value.

    Local losses must already have equal per-rank and accumulation weighting.
    Globally unused parameters retain grad=None; partially used ones receive
    zero contributions from ranks where unused. Capture this named list once
    after constructing the trainable adapter, before adapter switches.
    """
    named = sorted(named_parameters, key=lambda item: item[0])
    if not named:
        raise ValueError("No trainable parameters were provided")
    device = named[0][1].device
    present = torch.tensor([p.grad is not None for _, p in named], dtype=torch.int32, device=device)
    finite = torch.ones((), dtype=torch.int32, device=device)
    for _, parameter in named:
        if parameter.grad is not None:
            finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
    if active():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        return False
    if active():
        dist.all_reduce(present, op=dist.ReduceOp.SUM)
    world = dist.get_world_size() if active() else 1
    for used, (_, parameter) in zip(present.tolist(), named):
        if not used:
            parameter.grad = None
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        if active():
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(world)
        finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
    if active():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    return bool(finite.item())


def barrier():
    """Wait for all ranks when distributed execution is active."""
    if active():
        kwargs = (
            {"device_ids": [torch.cuda.current_device()]} if dist.get_backend() == "nccl" else {}
        )
        dist.barrier(**kwargs)


def cleanup():
    """Release the process group without adding a cleanup barrier."""
    if active():
        dist.destroy_process_group()


def create_output_directory(path, rank, device):
    """Only rank zero creates directories; every worker sees startup errors."""
    from pathlib import Path

    status = [None]
    if rank == 0:
        try:
            Path(path).mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            status[0] = f"{type(exc).__name__}: {exc}"
    if active():
        dist.broadcast_object_list(status, src=0, device=device)
    if status[0]:
        raise RuntimeError(status[0])
    barrier()
