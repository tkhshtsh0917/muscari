"""Hardware checks for CUDA and Apple MPS: devices, the SAE loss and the trainer."""

from __future__ import annotations

import pytest
import torch
from support_accelerators import ACCELERATORS
from tiny import grad_of

from muscari import (
    TopKSAE,
    TopKTrainer,
    TopKTrainerConfig,
    resolve_device,
)

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not ACCELERATORS, reason="neither CUDA nor MPS is available"),
]


def sparse_batch(generator: torch.Generator, directions: torch.Tensor) -> torch.Tensor:
    chosen = torch.randint(directions.shape[0], (512, 2), generator=generator)
    return directions[chosen].sum(dim=1)


def test_auto_device_prefers_an_accelerator() -> None:
    assert resolve_device("auto").type == ("cuda" if "cuda" in ACCELERATORS else "mps")


def test_explicit_device_is_accepted(device: str) -> None:
    assert resolve_device(device).type == device


@pytest.mark.parametrize("n_dead", [112, 500], ids=["few-dead", "most-dead"])
def test_loss_and_gradients_match_the_cpu(device: str, n_dead: int) -> None:
    x = torch.randn(256, 24)
    dead = torch.zeros(512, dtype=torch.bool)
    dead[512 - n_dead :] = True
    results = {}

    for name in ("cpu", device):
        torch.manual_seed(42)
        sae = TopKSAE(24, 512, 8).to(name)
        out = sae.loss(x.to(name), dead_mask=dead.to(name), aux_k=4)  # 500 dead > 64 * 4: the gathered path off CUDA
        (out["fvu"] + out["aux"]).backward()
        results[name] = (
            out["fvu"].item(),
            out["aux"].item(),
            [grad_of(parameter).cpu() for parameter in sae.parameters()],
        )

    assert results[device][0] == pytest.approx(results["cpu"][0], rel=1e-4)
    assert results[device][1] == pytest.approx(results["cpu"][1], rel=1e-4)
    for accelerated, reference in zip(results[device][2], results["cpu"][2], strict=True):
        assert torch.allclose(accelerated, reference, atol=1e-5)


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "bf16"])
def test_trainer_learns(device: str, amp: bool) -> None:
    if amp and device != "cuda":
        pytest.skip("bfloat16 autocast is only used on CUDA")

    cfg = TopKTrainerConfig(
        num_latents=256,
        k=4,
        aux_k=16,
        dead_after_tokens=4_000,
        total_tokens=512 * 200,
        batch_tokens=512,
        lr=3e-3,
        amp=amp,
        device=device,
    )
    trainer = TopKTrainer(cfg, d_in=24)
    generator = torch.Generator().manual_seed(42)
    directions = torch.nn.functional.normalize(torch.randn(64, 24, generator=generator), dim=-1)

    first = trainer.train_step(sparse_batch(generator, directions))
    for _ in range(199):
        last = trainer.train_step(sparse_batch(generator, directions))

    assert trainer.sae.decoder.device.type == device
    assert trainer.sae.decoder.dtype == torch.float32
    assert last["fvu"] < 0.5 * first["fvu"]


def test_bfloat16_loss_stays_close_to_float32() -> None:
    if "cuda" not in ACCELERATORS:
        pytest.skip("bfloat16 autocast is only used on CUDA")

    torch.manual_seed(42)
    sae = TopKSAE(24, 512, 8).cuda()
    x = torch.randn(256, 24, device="cuda")
    dead = torch.zeros(512, dtype=torch.bool, device="cuda")
    dead[400:] = True

    exact = sae.loss(x, dead_mask=dead, aux_k=32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mixed = sae.loss(x, dead_mask=dead, aux_k=32)
    (mixed["fvu"] + mixed["aux"]).backward()

    assert mixed["fvu"].item() == pytest.approx(exact["fvu"].item(), rel=0.02)
    assert mixed["aux"].item() == pytest.approx(exact["aux"].item(), rel=0.02)
    assert all(grad_of(parameter).dtype == torch.float32 for parameter in sae.parameters())
    assert all(torch.isfinite(grad_of(parameter)).all() for parameter in sae.parameters())
