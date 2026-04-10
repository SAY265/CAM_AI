import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.swa_utils import AveragedModel, SWALR
from tqdm.auto import tqdm
from dataset_loader import get_crop_dataloaders
from model import CropActionPredictor


def mixup_data(crops, contexts, bboxes, labels, alpha=0.2):
    """Mixup: trộn 2 samples để regularization."""
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0
    batch_size = crops.size(0)
    index = torch.randperm(batch_size, device=crops.device)
    mixed_crops = lam * crops + (1 - lam) * crops[index]
    mixed_contexts = lam * contexts + (1 - lam) * contexts[index]
    mixed_bboxes = lam * bboxes + (1 - lam) * bboxes[index]
    mixed_labels = lam * labels + (1 - lam) * labels[index]
    return mixed_crops, mixed_contexts, mixed_bboxes, mixed_labels


def save_checkpoint(epoch, model, optimizer, scheduler, best_val_loss, path="checkpoints/latest_checkpoint.pth"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
    }, path)


def train_model(num_epochs=100, batch_size=32, learning_rate=1e-4, device=None, resume=True):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    print("[*] Preparing data...")
    train_loader, val_loader = get_crop_dataloaders(batch_size=batch_size)
    print(f"[*] Batches - Train: {len(train_loader)} | Val: {len(val_loader)}")

    model = CropActionPredictor(num_outputs=5).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Params: {total_params:,} total | {trainable_params:,} trainable | {total_params-trainable_params:,} frozen")

    criterion = nn.SmoothL1Loss()
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate, weight_decay=1e-4
    )

    # OneCycleLR: warmup rồi cosine decay — tốt hơn CosineAnnealing
    steps_per_epoch = len(train_loader)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=learning_rate * 3,
        epochs=num_epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1,      # 10% warmup
        anneal_strategy='cos',
        div_factor=10,       # initial_lr = max_lr / 10
        final_div_factor=100 # final_lr = initial_lr / 100
    )

    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    start_epoch = 1
    patience_counter = 0
    patience = 30  # early stopping patience
    swa_start_epoch = int(num_epochs * 0.75)  # SWA bắt đầu ở 75% training
    os.makedirs("checkpoints", exist_ok=True)

    # SWA: Stochastic Weight Averaging — average weights ở cuối training
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=learning_rate * 0.5)
    swa_active = False

    checkpoint_path = "checkpoints/latest_checkpoint.pth"
    if resume and os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            best_val_loss = checkpoint['best_val_loss']
            start_epoch = checkpoint['epoch'] + 1
            model.to(device)
            print(f"[*] Resumed from epoch {start_epoch}")
        except Exception as e:
            print(f"[!] Checkpoint incompatible, training fresh: {e}")

    print("[*] TRAINING START...")
    print(f"[*] Mixup alpha=0.2 | SWA starts at epoch {swa_start_epoch} | Random Erasing p=0.2")
    for epoch in range(start_epoch, num_epochs + 1):
        start_time = time.time()
        train_loss = 0.0
        val_loss = 0.0
        val_mse = 0.0
        val_mae = 0.0

        # Activate SWA khi đến epoch threshold
        if epoch >= swa_start_epoch and not swa_active:
            swa_active = True
            print(f"\n[*] SWA activated at epoch {epoch}!")

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0.0
            running_mse = 0.0
            running_mae = 0.0
            pbar = tqdm(loader, desc=f"Epoch {epoch:03d}/{num_epochs:03d}",
                        leave=False, dynamic_ncols=True)

            for crops, contexts, bboxes, labels in pbar:
                crops = crops.to(device)
                contexts = contexts.to(device)
                bboxes = bboxes.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(crops, contexts, bboxes)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        if not swa_active:
                            scheduler.step()  # OneCycleLR steps per batch

                bs = crops.size(0)
                running_loss += loss.item() * bs
                if phase == 'val':
                    running_mse += criterion_mse(outputs, labels).item() * bs
                    running_mae += criterion_mae(outputs, labels).item() * bs

            epoch_loss = running_loss / len(loader.dataset)

            if phase == 'train':
                train_loss = epoch_loss
                # SWA: update averaged model + use SWA scheduler
                if swa_active:
                    swa_model.update_parameters(model)
                    swa_scheduler.step()
            else:
                val_loss = epoch_loss
                val_mse = running_mse / len(loader.dataset)
                val_mae = running_mae / len(loader.dataset)
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(best_model_wts, "checkpoints/best_model.pth")
                    patience_counter = 0
                else:
                    patience_counter += 1

        elapsed = time.time() - start_time
        lr = optimizer.param_groups[0]['lr']
        swa_tag = " [SWA]" if swa_active else ""
        print(f"Epoch {epoch:03d}/{num_epochs:03d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | LR: {lr:.6f} | Time: {elapsed:.1f}s{swa_tag}")

        save_checkpoint(epoch, model, optimizer, scheduler, best_val_loss, checkpoint_path)

        # Early stopping disabled
        # if patience_counter >= patience:
        #     print(f"\n[*] Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
        #     break

    print(f"\n[*] DONE! Best Val Loss: {best_val_loss:.4f}")
    print("[*] Best model: checkpoints/best_model.pth")

    # SWA: update BatchNorm stats and save
    if swa_active:
        print("[*] Updating SWA BatchNorm statistics...")
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        swa_path = "checkpoints/swa_model.pth"
        torch.save(swa_model.module.state_dict(), swa_path)
        print(f"[*] SWA model saved: {swa_path}")

        # Evaluate SWA model on val
        swa_model.eval()
        swa_val_loss = 0.0
        swa_val_mae = 0.0
        with torch.no_grad():
            for crops, contexts, bboxes, labels in val_loader:
                crops, contexts = crops.to(device), contexts.to(device)
                bboxes, labels = bboxes.to(device), labels.to(device)
                outputs = swa_model(crops, contexts, bboxes)
                swa_val_loss += criterion(outputs, labels).item() * crops.size(0)
                swa_val_mae += criterion_mae(outputs, labels).item() * crops.size(0)
        swa_val_loss /= len(val_loader.dataset)
        swa_val_mae /= len(val_loader.dataset)
        print(f"[*] SWA Val Loss: {swa_val_loss:.4f} | SWA MAE: {swa_val_mae:.4f}")

        if swa_val_loss < best_val_loss:
            torch.save(swa_model.module.state_dict(), "checkpoints/best_model.pth")
            print("[*] SWA model is BETTER! Saved as best_model.pth")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Dual-Stream YOLO + Regression")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--fresh', action='store_true', help='Fresh training from scratch')

    args = parser.parse_args()

    train_model(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume=not args.fresh
    )
