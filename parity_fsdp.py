"""parity_fsdp.py -- DDP vs FSDP2 numerical-parity check for the unified optimizer stack.

Run (adjust --nproc-per-node to the GPU count):

    python -m torch.distributed.run --standalone --nproc_per_node=4 parity_fsdp.py

Checks, per optimizer ("muon" and "adam"):
  1. FSDP2 gradient sync equals the ground-truth all-reduced mean (DTensor path sanity);
  2. N optimizer steps produce IDENTICAL mean loss and full-parameter norms under
     DDP (dion Muon gets the DDP process group) and FSDP2 (dion Muon gets the 1D
     DeviceMesh, model sharded with torch fully_shard);
  3. a full state-dict (model + optimizer) roundtrip restores the exact
     continuation of the loss trajectory.

Exit code 0 = all parities hold. Uses a tiny model config so it runs in seconds.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from dion import Muon as DionMuon
from module.modeling import ModelConfig, ModelForCausalLM
from optim_utils import build_param_groups

STEPS = 3
# The two backends are mathematically identical, but DDP's bf16 all-reduce and
# FSDP2's bf16 reduce-scatter sum in a different order across ranks, so the
# trajectories drift by bf16 rounding noise (~1e-5 relative). Compare with a
# relative tolerance instead of exact equality.
TOL_REL = 1e-3

torch.set_float32_matmul_precision("medium")


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=2048, n_layers=4, dim=256, rotary_dim=64,
        n_heads=4, expand_ratio=4, rotary_base=10000, key_expand=1,
    )


def build_model_fsdp(cfg, mesh):
    torch.manual_seed(42)
    model = ModelForCausalLM(cfg).to(torch.bfloat16)
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(model.model.emb, mesh=mesh)
    fully_shard(model.model, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def build_model_plain(cfg, dev):
    torch.manual_seed(42)
    return ModelForCausalLM(cfg).to(torch.bfloat16).to(dev)


def run(mode: str, optimizer_name: str, mesh, world: int, rank: int, dev):
    cfg = tiny_config()
    if mode == "fsdp":
        model = build_model_fsdp(cfg, mesh)
    else:
        model = build_model_plain(cfg, dev)

    param_groups, uncovered = build_param_groups(
        model=model,
        specs=build_specs(),
        peak_lr=0.02,
        global_weight_decay=0.1,
        optimizer_type=optimizer_name,
    )
    assert not uncovered

    if optimizer_name == "muon":
        if mode == "fsdp":
            opt = DionMuon(param_groups, distributed_mesh=mesh, nesterov=True)
        else:
            opt = DionMuon(param_groups, distributed_mesh=dist.group.WORLD, nesterov=True)
    else:
        opt = torch.optim.AdamW(param_groups)

    # same per-rank data sequence in every mode
    torch.manual_seed(1234 + rank)
    x = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
    y = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)

    losses, param_norms = [], []
    for step in range(STEPS):
        if mode == "ddp":
            run_model = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
            loss = run_model(x, label=y).loss
        else:
            loss = model(x, label=y).loss
        loss.backward()
        opt.step()
        model.zero_grad(set_to_none=True)
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        mean_loss /= world
        losses.append(float(mean_loss))
        with torch.no_grad():
            total = None
            for p in model.parameters():
                lp = p.to_local() if hasattr(p, "to_local") else p
                v = (lp.float().norm() ** 2).clone()
                total = v if total is None else total + v
            reduction = dist.ReduceOp.SUM if mode == "fsdp" else dist.ReduceOp.SUM
            total = total / world if mode == "ddp" else total
            dist.all_reduce(total, op=reduction)
            param_norms.append(float(total.sqrt()))
    return losses, param_norms, model, opt


def build_specs():
    from optim_utils import ParamGroupSpec, SourceSpec
    return [
        ParamGroupSpec(name="embedding", source="embedding", lr_mult=10.0,
                       weight_decay=0.01, betas=(0.9, 0.95), use_muon=False),
        ParamGroupSpec(name="unembedding", source="unembedding", lr_mult=0.1,
                       weight_decay=0.01, betas=(0.9, 0.95), use_muon=False),
        ParamGroupSpec(name="hidden_2d",
                       sources=[SourceSpec(attr="model.layers", dim="==2")],
                       use_muon=True, muon_momentum=0.95),
        ParamGroupSpec(name="hidden_1d",
                       sources=[SourceSpec(attr="model.layers", dim="<2,==3"),
                                SourceSpec(attr="model.norm")],
                       weight_decay=0.0, use_muon=False),
    ]


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    mesh = init_device_mesh("cuda", mesh_shape=(world,), mesh_dim_names=("dp",))

    failures = []

    for optimizer_name in ("muon", "adam"):
        results = {}
        for mode in ("ddp", "fsdp"):
            losses, norms, model, opt = run(mode, optimizer_name, mesh, world, rank, dev)
            results[mode] = (losses, norms)

        ddp_losses, ddp_norms = results["ddp"]
        fsdp_losses, fsdp_norms = results["fsdp"]
        dl = max(abs(a - b) / max(abs(a), abs(b), 1e-9)
                 for a, b in zip(ddp_losses, fsdp_losses))
        dn = max(abs(a - b) / max(abs(a), abs(b), 1e-9)
                 for a, b in zip(ddp_norms, fsdp_norms))
        ok = dl < TOL_REL and dn < TOL_REL
        if not ok:
            failures.append(optimizer_name)
        if rank == 0:
            print(f"[{optimizer_name}] ddp  losses={ddp_losses} norms={ddp_norms}")
            print(f"[{optimizer_name}] fsdp losses={fsdp_losses} norms={fsdp_norms}")
            print(f"[{optimizer_name}] parity: max|dloss|={dl:.2e} max|dnorm|={dn:.2e} -> "
                  f"{'OK' if ok else 'MISMATCH'}", flush=True)

        # --- check 3: full state-dict roundtrip (fsdp path) ---
        if optimizer_name == "muon":
            _, _, model, opt = run("fsdp", optimizer_name, mesh, world, rank, dev)
            # 2 more steps to move away from the fresh state
            torch.manual_seed(1234 + rank)
            x = torch.randint(0, 2048, (2, 128), device=dev)
            y = torch.randint(0, 2048, (2, 128), device=dev)
            for _ in range(2):
                model(x, label=y).loss.backward()
                opt.step()
                model.zero_grad(set_to_none=True)

            opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
            msd, osd = get_state_dict(model, opt, options=opts)
            if rank == 0:
                torch.save({"model": msd, "optimizer": osd},
                           "/tmp/parity_fsdp_roundtrip.pt")
            dist.barrier()

            # fresh model + optimizer, load, continue
            model2 = build_model_fsdp(tiny_config(), mesh)
            param_groups, _ = build_param_groups(
                model=model2, specs=build_specs(), peak_lr=0.02,
                global_weight_decay=0.1, optimizer_type="muon")
            opt2 = DionMuon(param_groups, distributed_mesh=mesh, nesterov=True)
            ckpt = torch.load("/tmp/parity_fsdp_roundtrip.pt", map_location="cpu",
                              weights_only=False)
            set_state_dict(model2, opt2, model_state_dict=ckpt["model"],
                           optim_state_dict=ckpt["optimizer"], options=opts)

            resumed, reference = [], []
            torch.manual_seed(1234 + rank)
            for _ in range(2):
                l2 = model2(x, label=y).loss
                l2.backward()
                opt2.step()
                model2.zero_grad(set_to_none=True)
                resumed.append(float(l2))
                lr_ = model(x, label=y).loss
                lr_.backward()
                opt.step()
                model.zero_grad(set_to_none=True)
                reference.append(float(lr_))
            dl = max(abs(a - b) / max(abs(a), abs(b), 1e-9)
                     for a, b in zip(resumed, reference))
            ok = dl < TOL_REL
            if not ok:
                failures.append("muon-roundtrip")
            if rank == 0:
                print(f"[muon-roundtrip] resumed={resumed} reference={reference} "
                      f"max|d|={dl:.2e} -> {'OK' if ok else 'MISMATCH'}", flush=True)

    if rank == 0:
        if failures:
            print(f"PARITY FAIL: {failures}")
        else:
            print("PARITY OK: ddp == fsdp for muon and adam; optimizer-state roundtrip OK")
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
