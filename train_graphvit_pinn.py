"""Train script for GraphViT model on the Eagle dataset.

Args:
    epoch (int): number of epochs to train the model. Default is 1000
    lr (float): learning rate for the optimizer. Default is 1e-4
    data_path (Path): path to the dataset.
    n_cluster (int): number of clusters to use. Use 1, 10, 20, 30 or 40
    horizon_val (int): number of timestep to validate on. Default is 25
    horizon_train (int): number of timestep to train on. Default is 6
    w_size (int): size of the latent representation. Default is 512
    alpha (float): Weighting for the pressure term in the loss. Default is 0.1
    batch_size (int): batch size for training. Default is 2

Notes:
    Contrary to what mentioned in the appendix of the paper, the model is trained with
    a training window of 6 time steps (and not 8).
"""

import torch
import random
import argparse
import numpy as np
import torch.nn as nn

from tqdm import tqdm
from pathlib import Path
from torch.utils.data import DataLoader

from Models.graphViTPINN import GraphViT
from Dataloader.eagle import EagleDataset, collate

parser = argparse.ArgumentParser()
parser.add_argument("--dataset-path", type=Path)
parser.add_argument("--cluster-path", type=Path)
parser.add_argument("--run-id", type=str)
parser.add_argument("--output-path", type=Path)
parser.add_argument("--n-cluster", type=int)
parser.add_argument("--epoch", default=1000, type=int)
parser.add_argument("--lr", default=1e-4, type=float)
parser.add_argument("--horizon-val", default=25, type=int)
parser.add_argument("--horizon-train", default=6, type=int)
parser.add_argument("--w-size", default=512, type=int)
parser.add_argument("--alpha", default=0.1, type=float)
parser.add_argument("--batch-size", default=2, type=int)

# --- Physics/rollout parameters (all optional; default keeps behavior unchanged)
parser.add_argument('--dt', type=float, default=1.0, help='Time step used in physics loss')
parser.add_argument('--rho', type=float, default=1.0, help='Fluid density')
parser.add_argument('--nu',  type=float, default=1e-3, help='Kinematic viscosity')

# Ablation switches (0.0 disables each term)
parser.add_argument('--lambda-div', dest='lambda_div', type=float, default=0.0,
                    help='Weight for divergence penalty')
parser.add_argument('--lambda-mom', dest='lambda_mom', type=float, default=0.0,
                    help='Weight for momentum residual penalty')
parser.add_argument('--lambda-bc',  dest='lambda_bc',  type=float, default=0.0,
                    help='Weight for boundary condition penalty')
parser.add_argument('--lambda-spec', dest='lambda_spec', type=float, default=0.0,
                    help='Weight for spectrum/structure penalty')
parser.add_argument('--spec-grid', type=int, default=64,
                    help='FFT grid size for spectrum term')
parser.add_argument('--phys-warmup-epochs', type=int, default=0,
                    help='Linearly ramp physics loss from 0→1 over this many epochs (0 disables ramp)')
parser.add_argument('--data-decay-start', type=int, default=0,
                    help='Epoch offset (relative to resume) to begin decaying data loss.')
parser.add_argument('--data-decay-epochs', type=int, default=0,
                    help='Number of epochs to linearly decay data loss to its minimum (0 disables).')
parser.add_argument('--data-min-factor', type=float, default=1.0,
                    help='Minimum multiplier for data loss after decay (<=1.0; e.g., 0.5 halves data loss).')

parser.add_argument('--resume-ckpt', type=Path, default=None,
                    help='Path to checkpoint to resume from (model state_dict or rich dict).')
parser.add_argument('--resume-epoch', type=int, default=0,
                    help='Epoch index to start from (0-based). Loop runs range(resume_epoch, epoch).')
                    
args = parser.parse_args()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MSE = nn.MSELoss()


def get_loss(velocity, pressure, output, state_hat, target, mask):
    velocity = velocity[:, 1:]
    pressure = pressure[:, 1:]
    velocity_hat = state_hat[:, 1:, :, :2]
    mask = mask[:, 1:].unsqueeze(-1)

    rmse_velocity = torch.sqrt(
        ((velocity * mask - velocity_hat * mask) ** 2).mean(dim=(-1))
    )
    loss_velocity = torch.mean(rmse_velocity)
    losses = {}

    pressure_hat = state_hat[:, 1:, :, 2:]
    rmse_pressure = torch.sqrt(
        ((pressure * mask - pressure_hat * mask) ** 2).mean(dim=(-1))
    )
    loss_pressure = torch.mean(rmse_pressure)
    loss = MSE(target[..., :2] * mask, output[..., :2] * mask) + args.alpha * MSE(
        target[..., 2:] * mask, output[..., 2:] * mask
    )
    loss = loss

    losses["MSE_pressure"] = loss_pressure
    losses["loss"] = loss
    losses["MSE_velocity"] = loss_velocity

    return losses


def validate(model: nn.Module, dataloader: DataLoader, epoch: int = 0):
    with torch.no_grad():
        total_loss, cpt = 0, 0
        model.eval()
        for i, x in enumerate(tqdm(dataloader, desc="Validation")):
            mesh_pos = x["mesh_pos"].to(device)
            edges = x["edges"].to(device).long()
            velocity = x["velocity"].to(device)
            pressure = x["pressure"].to(device)
            node_type = x["node_type"].to(device)
            mask = x["mask"].to(device)
            clusters = x["cluster"].to(device).long()
            clusters_mask = x["cluster_mask"].to(device).long()

            state = torch.cat([velocity, pressure], dim=-1)
            state_hat, output, target = model(
                mesh_pos,
                edges,
                state,
                node_type,
                clusters,
                clusters_mask,
                apply_noise=False,
            )

            state_hat[..., :2], state_hat[..., 2:] = dataloader.dataset.denormalize(
                state_hat[..., :2], state_hat[..., 2:]
            )
            velocity, pressure = dataloader.dataset.denormalize(velocity, pressure)

            costs = get_loss(velocity, pressure, output, state_hat, target, mask)
            total_loss += costs["loss"].item()
            cpt += mesh_pos.shape[0]
    results = total_loss / cpt
    print(f"=== EPOCH {epoch + 1} ===\n{results}")
    return results


def main():
    print(args)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    print('Loading datasets...')

    train_dataset = EagleDataset(
        args.dataset_path,
        cluster_path=args.cluster_path,
        split="train",
        window_length=args.horizon_train,
        n_cluster=args.n_cluster,
        normalized=True,
    )
    valid_dataset = EagleDataset(
        args.dataset_path,
        cluster_path=args.cluster_path,
        split="valid",
        window_length=args.horizon_val,
        n_cluster=args.n_cluster,
        normalized=True,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate,
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate,
    )

    print('Datasets loaded.')
    print('Building model...')

    model = GraphViT(state_size=4, w_size=args.w_size, n_attention = 1, n_heads = 1)
    # if torch.cuda.device_count() > 1:
    #     print(f"Using {torch.cuda.device_count()} GPUs", flush=True)
    #     model = nn.DataParallel(model)

    model.to(device)

    print('Model built.')

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Resume from checkpoint
    start_epoch = args.resume_epoch if args.resume_epoch is not None else 0
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        ckpt = torch.load(args.resume_ckpt, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "optim" in ckpt:
                try:
                    optim.load_state_dict(ckpt["optim"])
                except Exception as e:
                    print(f"[Resume] Optimizer state not loaded: {e}")
            if "epoch" in ckpt and args.resume_epoch == 0:
                start_epoch = int(ckpt["epoch"])
            print(f"[Resume] Loaded rich checkpoint from '{args.resume_ckpt}'. Start epoch = {start_epoch}")
        else:
            # assume plain model state_dict
            try:
                model.load_state_dict(ckpt)
                print(f"[Resume] Loaded model state_dict from '{args.resume_ckpt}'. Start epoch = {start_epoch}")
            except Exception as e:
                raise RuntimeError(f"Could not load checkpoint '{args.resume_ckpt}': {e}")
    else:
        if args.resume_ckpt is not None:
            print(f"[Resume] Checkpoint '{args.resume_ckpt}' not found. Starting fresh.")
        else:
            print("[Resume] No checkpoint provided. Starting fresh.")   

    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print("#params:", params)

    memory = torch.inf
    # output_ckpt = (args.output_path / args.run_id).with_suffix(".nn")
    # output_ckpt.mkdir(parents=True, exist_ok=True)
    print("Running baseline validation before training/resuming...")
    memory = validate(model, valid_dataloader, epoch=max(0, start_epoch - 1))
    print(f"[Baseline] memory (best val so far) = {memory:.6f}")

    out_dir = args.output_path / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    output_ckpt = out_dir / (args.run_id + ".nn")
    
    data_losses = []
    phys_losses = []
    training_steps = []

    for epoch in range(start_epoch, args.epoch):
        model.train()

        for i, x in enumerate(tqdm(train_dataloader, desc="Training")):
            mesh_pos = x["mesh_pos"].to(device)
            edges = x["edges"].to(device).long()
            velocity = x["velocity"].to(device)
            pressure = x["pressure"].to(device)
            node_type = x["node_type"].to(device)
            mask = x["mask"].to(device)
            clusters = x["cluster"].to(device).long()
            clusters_mask = x["cluster_mask"].to(device).long()

            state = torch.cat([velocity, pressure], dim=-1)
            state_hat, output, target = model(
                mesh_pos,
                edges,
                state,
                node_type,
                clusters,
                clusters_mask,
                apply_noise=True,
            )

            state_hat[..., :2], state_hat[..., 2:] = train_dataset.denormalize(
                state_hat[..., :2], state_hat[..., 2:]
            )
            velocity, pressure = train_dataset.denormalize(velocity, pressure)

            costs = get_loss(velocity, pressure, output, state_hat, target, mask)

            # Linearly decay data loss multiplier from 1.0 → args.data_min_factor
            # starting at (start_epoch + args.data_decay_start) over args.data_decay_epochs epochs.
            effective_epoch = epoch - start_epoch
            if args.data_decay_epochs > 0 and effective_epoch + 1 > args.data_decay_start:
                steps_into_decay = effective_epoch + 1 - args.data_decay_start
                progress = min(1.0, steps_into_decay / float(args.data_decay_epochs))
                data_factor = 1.0 - (1.0 - args.data_min_factor) * progress
            else:
                data_factor = 1.0

            # Linear ramp: 0→1 across phys-warmup-epochs, aligned to resume start
            if args.phys_warmup_epochs > 0:
                effective_epoch = epoch - start_epoch
                phys_factor = min(1.0, float(effective_epoch + 1) / float(args.phys_warmup_epochs))
            else:
                phys_factor = 1.0

            # Physics-informed loss (ablations controlled by args.
            # Defaults are zero (off) if the flag is absent.
            dt_value = getattr(args, "dt", 1.0)
            debug_now = (i % 100 == 0)
            L_phys, phys_terms = model.compute_physics_loss(
                mesh_pos=mesh_pos,               
                edges=edges,                     
                node_type=node_type,            
                velocity_hat=state_hat,         
                rho=getattr(args, "rho", 1.0),
                nu=getattr(args, "nu", 1.0e-3),
                dt=dt_value,
                lambda_div=getattr(args, "lambda_div", 0.0),
                lambda_mom=getattr(args, "lambda_mom", 0.0),
                lambda_bc=getattr(args, "lambda_bc", 0.0),
                lambda_spec=getattr(args, "lambda_spec", 0.0),
                spec_grid=getattr(args, "spec_grid", 64),
                debug_print=debug_now,
                debug_tag=f"ep{epoch}/it{i}"
            )

            optim.zero_grad()

            total_loss = data_factor * costs["loss"] + phys_factor * L_phys
            total_loss.backward()

            data_losses.append(costs["loss"].item())
            phys_losses.append(L_phys.item())
            training_steps.append(epoch * len(train_dataloader) + i)

            optim.step()
        error = validate(model, valid_dataloader, epoch=epoch)
        print(f"Epoch {epoch + 1}, Validation Loss: {error}", flush=True)
        if error < memory:
            memory = error
            torch.save(model.state_dict(), output_ckpt)
            print("Saved!", flush=True)
        print("Data Losses:", np.mean(data_losses[-len(train_dataloader):]))
        print("Physics Losses:", np.mean(phys_losses[-len(train_dataloader):]))

    validate(model, valid_dataloader)


if __name__ == "__main__":
    main()
