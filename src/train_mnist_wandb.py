import argparse, os, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import wandb

def set_seed(seed: int = 1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class MLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                 # (1, 28, 28) -> 784
            nn.Linear(784, hidden), nn.ReLU(),
            nn.Linear(hidden, 10)         # 10 logits
        )
    def forward(self, x): return self.net(x)

def train_one_epoch(model, loader, device, opt, loss_fn, step_offset=0):
    model.train()
    total_loss = 0.0
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        wandb.log({"train/loss": loss.item()}, step=step_offset + step)
    return total_loss / len(loader), step_offset + len(loader)

@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item()
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), correct / total

def main():
    parser = argparse.ArgumentParser(description="MNIST trainer with W&B logging")
    parser.add_argument("--project", type=str, default="mnist-trainer",
                        help="W&B project name (groups related runs)")
    parser.add_argument("--run_name", type=str, default="baseline",
                        help="W&B run name (this specific training run)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    set_seed(args.seed)

    # Initialize W&B; it auto-captures config
    wandb.init(project=args.project, name=args.run_name, config=vars(args))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wandb.config.update({"device": device})

    # Data: download to ./data by default
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.5,), (0.5,))])
    train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_data  = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    pin = (device == "cuda")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=pin)
    test_loader  = DataLoader(test_data, batch_size=256, shuffle=False,
                              num_workers=2, pin_memory=pin)

    model = MLP(hidden=args.hidden).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    wandb.watch(model, log="all", log_freq=100)  # logs gradients/params intermittently

    os.makedirs("checkpoints", exist_ok=True)
    best_acc, global_step = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss, global_step = train_one_epoch(model, train_loader, device, opt, loss_fn, step_offset=global_step)
        val_loss, val_acc = evaluate(model, test_loader, device, loss_fn)
        wandb.log({"epoch": epoch, "val/loss": val_loss, "val/acc": val_acc,
                   "lr": opt.param_groups[0]["lr"]}, step=global_step)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = "checkpoints/mnist_mlp_best.pt"
            torch.save({"model_state": model.state_dict(), "config": vars(args)}, ckpt_path)
            # log best model as a W&B artifact
            art = wandb.Artifact("mnist-mlp", type="model")
            art.add_file(ckpt_path)
            wandb.log_artifact(art)

    wandb.summary["best/val_acc"] = best_acc
    print(f"Best val_acc: {best_acc:.4f}")

if __name__ == "__main__":
    main()
