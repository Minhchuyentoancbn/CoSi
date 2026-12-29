"""Run with: torchrun --standalone --nproc_per_node=2 tests/test_distributed.py."""

import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cl4dlm.distributed import average_gradients, broadcast_trainable, cleanup, setup


def make_parameters(rank):
    """Use different initial weights to test the initial broadcast."""
    return {
        "weight": torch.nn.Parameter(torch.tensor([1.0, -0.5]) + rank),
        "bias": torch.nn.Parameter(torch.tensor(0.25 + rank)),
        "optional": torch.nn.Parameter(torch.tensor(0.5 + rank)),
        "unused": torch.nn.Parameter(torch.tensor(7.0 + rank)),
    }


def sample_loss(parameters, owner, sample):
    """A regression loss plus a parameter used by rank zero only."""
    x = torch.tensor([float(owner + sample + 1), float(1 - 2 * sample)])
    target = float(2 * owner - sample)
    result = ((parameters["weight"] * x).sum() + parameters["bias"] - target).square()
    if owner == 0:
        result = result + parameters["optional"].square()
    return result


def main():
    """Compare distributed accumulation to the exact serial global batch."""
    rank, world, _ = setup(cpu=True)
    try:
        if world != 2:
            raise RuntimeError("This test requires exactly two processes")
        parameters = make_parameters(rank)
        named = list(parameters.items())
        broadcast_trainable(named)
        reference = make_parameters(0)
        optimizer = torch.optim.SGD(parameters.values(), lr=0.125, weight_decay=0.1)
        reference_optimizer = torch.optim.SGD(reference.values(), lr=0.125, weight_decay=0.1)

        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            for sample in range(2):
                (sample_loss(parameters, rank, sample) / 2).backward()
            serial_loss = sum(
                sample_loss(reference, owner, sample)
                for owner in range(world)
                for sample in range(2)
            ) / (2 * world)
            serial_loss.backward()
            assert average_gradients(named)
            for name in parameters:
                if reference[name].grad is None:
                    assert parameters[name].grad is None
                else:
                    torch.testing.assert_close(parameters[name].grad, reference[name].grad)
            optimizer.step()
            reference_optimizer.step()
            for name in parameters:
                torch.testing.assert_close(parameters[name], reference[name])
        assert parameters["unused"].item() == 7.0

        optimizer.zero_grad(set_to_none=True)
        parameters["weight"].sum().backward()
        if rank == 1:
            parameters["weight"].grad[0] = float("nan")
        assert not average_gradients(named)

        optimizer.zero_grad(set_to_none=True)
        parameters["weight"].grad = torch.full_like(
            parameters["weight"], torch.finfo(torch.float32).max * 0.75
        )
        assert not average_gradients(named), "Finite inputs whose sum overflows must fail"
        if rank == 0:
            print(
                "PASS: serial/distributed equivalence, missing gradients, unused parameters, NaN and overflow gates"
            )
    finally:
        cleanup()


if __name__ == "__main__":
    main()
