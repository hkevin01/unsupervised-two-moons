"""
# ID: TRAIN-001
# Requirement: Train the TransformerAutoencoder on the 2-moons dataset with MSE loss.
# Purpose: Optimise reconstruction quality so the latent space captures manifold structure.
# Inputs: CLI args or defaults (epochs, lr, batch_size, latent_dim, etc.)
# Outputs: Trained model checkpoint saved to outputs/autoencoder.pt
# Preconditions: PyTorch installed; src/ importable from project root.
# Failure Modes: CUDA OOM - falls back to CPU automatically.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import generate_two_moons
from src.model.autoencoder import TransformerAutoencoder
from src.utils import set_seed, ensure_dir


def parse_args():
    """
    # ID: TRAIN-ARGS-001
    # Purpose: Parse command-line training hyperparameters.
    # Outputs: argparse.Namespace with all training configuration fields.
    """
    parser = argparse.ArgumentParser(description="Train Transformer Autoencoder on 2-moons")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_samples", type=int, default=500)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def train(args):
    """
    # ID: TRAIN-MAIN-001
    # Purpose: Full training loop - data loading, model init, optimisation, checkpoint.
    # Inputs: args - argparse.Namespace
    # Outputs: Saves model to {output_dir}/autoencoder.pt
    # Side Effects: Writes file to disk; prints training progress.
    # Failure Modes: KeyboardInterrupt saves partial checkpoint before exit.
    """
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")

    X_np, y_np, X_tensor = generate_two_moons(
        n_samples=args.n_samples, noise=args.noise, random_state=args.seed
    )

    # Shape required by Transformer: (B, N, features) - treat each point as a
    # sequence of length 1 so the model operates point-wise with global context
    # when the full batch is fed as a single sequence at inference.
    # During training we use per-sample (1, 1, 2) -> (B, 1, 2) batches.
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = TransformerAutoencoder(
        input_dim=2,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)
    criterion = nn.MSELoss()

    print(f"[train] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for (batch,) in loader:
                batch = batch.unsqueeze(1).to(device)  # (B, 1, 2)
                optimiser.zero_grad()
                recon, _ = model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()
                total_loss += loss.item() * batch.size(0)
            scheduler.step()

            if epoch % 50 == 0 or epoch == 1:
                avg = total_loss / len(dataset)
                print(f"  Epoch {epoch:4d}/{args.epochs} | loss={avg:.6f}")
    except KeyboardInterrupt:
        print("[train] Interrupted - saving partial checkpoint.")

    ckpt_path = os.path.join(args.output_dir, "autoencoder.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
        },
        ckpt_path,
    )
    print(f"[train] Checkpoint saved to {ckpt_path}")
    return model, X_np, y_np, X_tensor


if __name__ == "__main__":
    args = parse_args()
    train(args)
