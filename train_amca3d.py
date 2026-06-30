import argparse
import os

import torch
from torch.utils.data import DataLoader, random_split

from amca3d_dataset import AMCA3DCubeDataset
from amca3d_losses import StrategyALoss
from probabilistic_unet_3d_strategy_a import ProbabilisticUnet3DStrategyA
from utils import l2_regularisation


def move_batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device)
    return out


def train_one_epoch(model, loader, optimizer, criterion, device, beta, lambda_reg):
    model.train()
    running = {
        "total": 0.0,
        "recon": 0.0,
        "kl": 0.0,
    }

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        # Posterior input channel is a single segmentation-like map.
        posterior_mask = batch["boundary"]

        model.forward(batch["x"], segm=posterior_mask, training=True)
        z_post = model.posterior_latent_space.rsample()
        outputs = model.reconstruct(z_post)

        losses = criterion(outputs, batch)
        kl_value = torch.mean(model.kl_divergence())

        reg_loss = (
            l2_regularisation(model.posterior)
            + l2_regularisation(model.prior)
            + l2_regularisation(model.fcomb.layers)
        )

        loss = losses["total_reconstruction"] + beta * kl_value + lambda_reg * reg_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running["total"] += loss.item()
        running["recon"] += losses["total_reconstruction"].item()
        running["kl"] += kl_value.item()

    n = max(len(loader), 1)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, beta, lambda_reg):
    model.eval()
    running = {
        "total": 0.0,
        "recon": 0.0,
        "kl": 0.0,
    }

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        posterior_mask = batch["boundary"]

        model.forward(batch["x"], segm=posterior_mask, training=True)
        z_post = model.posterior_latent_space.rsample()
        outputs = model.reconstruct(z_post)

        losses = criterion(outputs, batch)
        kl_value = torch.mean(model.kl_divergence())
        reg_loss = (
            l2_regularisation(model.posterior)
            + l2_regularisation(model.prior)
            + l2_regularisation(model.fcomb.layers)
        )
        loss = losses["total_reconstruction"] + beta * kl_value + lambda_reg * reg_loss

        running["total"] += loss.item()
        running["recon"] += losses["total_reconstruction"].item()
        running["kl"] += kl_value.item()

    n = max(len(loader), 1)
    return {k: v / n for k, v in running.items()}


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = AMCA3DCubeDataset(args.dataset_dir)
    val_size = int(len(dataset) * args.val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = ProbabilisticUnet3DStrategyA(
        input_channels=args.input_channels,
        num_filters=[int(x) for x in args.filters.split(",")],
        latent_dim=args.latent_dim,
        no_convs_fcomb=args.no_convs_fcomb,
        beta=args.beta,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    criterion = StrategyALoss(
        lambda_occ=args.lambda_occ,
        lambda_boundary=args.lambda_boundary,
        lambda_quat=args.lambda_quat,
        lambda_const=args.lambda_const,
        use_occupancy=args.use_occupancy,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            beta=args.beta,
            lambda_reg=args.lambda_reg,
        )
        val_stats = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            beta=args.beta,
            lambda_reg=args.lambda_reg,
        )

        print(
            "Epoch {}/{} | train total {:.5f} recon {:.5f} kl {:.5f} | val total {:.5f} recon {:.5f} kl {:.5f}".format(
                epoch,
                args.epochs,
                train_stats["total"],
                train_stats["recon"],
                train_stats["kl"],
                val_stats["total"],
                val_stats["recon"],
                val_stats["kl"],
            )
        )

        if val_stats["total"] < best_val:
            best_val = val_stats["total"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "args": vars(args),
                },
                os.path.join(args.out_dir, "best_model.pt"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AMCA3D probabilistic 3D U-Net (Strategy A)")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Directory with .npz AMCA3D samples")
    parser.add_argument("--out-dir", type=str, default="checkpoints_amca3d")
    parser.add_argument("--input-channels", type=int, default=1)
    parser.add_argument("--filters", type=str, default="16,32,64,96")
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--no-convs-fcomb", type=int, default=4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda-occ", type=float, default=1.0)
    parser.add_argument("--lambda-boundary", type=float, default=1.0)
    parser.add_argument("--lambda-quat", type=float, default=1.0)
    parser.add_argument("--lambda-const", type=float, default=0.0)
    parser.add_argument("--lambda-reg", type=float, default=1e-5)
    parser.add_argument("--use-occupancy", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    main(args)
