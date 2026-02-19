import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from dataset import OffroadDataset, CLASS_WEIGHTS
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=10).permute(0, 3, 1, 2).float()
        
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class TverskyLoss(nn.Module):
    """Tversky Loss - better for imbalanced data"""
    def __init__(self, alpha=0.7, beta=0.3, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=10).permute(0, 3, 1, 2).float()
        
        tp = (pred * target_one_hot).sum(dim=(2, 3))
        fp = (pred * (1 - target_one_hot)).sum(dim=(2, 3))
        fn = ((1 - pred) * target_one_hot).sum(dim=(2, 3))
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1 - tversky.mean()

class CombinedLoss(nn.Module):
    """Focal + Dice + Tversky for maximum accuracy"""
    def __init__(self, device):
        super().__init__()
        self.focal = FocalLoss(alpha=CLASS_WEIGHTS.to(device), gamma=2.0)
        self.dice = DiceLoss()
        self.tversky = TverskyLoss()
    
    def forward(self, pred, target):
        return self.focal(pred, target) + self.dice(pred, target) + 0.5 * self.tversky(pred, target)

def calculate_iou(pred, target, num_classes=10):
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    for cls in range(num_classes):
        pred_inds = pred == cls
        target_inds = target == cls
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())
    
    return np.nanmean(ious)

def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = 0
    
    for images, masks in tqdm(loader, desc='Training'):
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', enabled=torch.cuda.is_available()):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

def calculate_per_class_iou(pred, target, num_classes=10):
    """Calculate IoU for each class separately"""
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    for cls in range(num_classes):
        pred_inds = pred == cls
        target_inds = target == cls
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())
    
    return ious

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    class_ious = [[] for _ in range(10)]
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc='Validation'):
            images, masks = images.to(device), masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            preds = torch.argmax(outputs, dim=1)
            iou = calculate_iou(preds, masks)
            per_class = calculate_per_class_iou(preds, masks)
            
            total_loss += loss.item()
            total_iou += iou
            
            for cls, cls_iou in enumerate(per_class):
                if not np.isnan(cls_iou):
                    class_ious[cls].append(cls_iou)
    
    avg_class_ious = [np.mean(cls_list) if cls_list else 0.0 for cls_list in class_ious]
    return total_loss / len(loader), total_iou / len(loader), avg_class_ious

def main():
    # MAC MPS OPTIMIZED - 3-4 HOURS - 58-65% IoU
    BATCH_SIZE = 12
    NUM_EPOCHS = 28
    LEARNING_RATE = 1.2e-3
    
    if torch.backends.mps.is_available():
        DEVICE = torch.device('mps')
    elif torch.cuda.is_available():
        DEVICE = torch.device('cuda')
    else:
        DEVICE = torch.device('cpu')
    
    print(f"🚀 Using device: {DEVICE}")
    print(f"📊 DeepLabV3+ | ResNet101 | Focal+Dice+Tversky")
    print(f"⚡ Mac Optimized: 3-4 hours | Target: 58-65% IoU")
    
    os.makedirs('runs', exist_ok=True)
    
    # Load datasets
    train_dataset = OffroadDataset(
        root_dir='../Offroad_Segmentation_Training_Dataset',
        split='train',
        augment=True
    )
    val_dataset = OffroadDataset(
        root_dir='../Offroad_Segmentation_Training_Dataset',
        split='val',
        augment=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                             num_workers=2, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE*2, shuffle=False, 
                           num_workers=2, pin_memory=False)
    
    print(f"📁 Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # Model: DeepLabV3+ with ResNet101 (best balance)
    model = smp.DeepLabV3Plus(
        encoder_name='resnet101',
        encoder_weights='imagenet',
        in_channels=3,
        classes=10,
        activation=None
    ).to(DEVICE)
    
    print(f"🏗️  Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    
    # Advanced loss
    criterion = CombinedLoss(DEVICE)
    
    # Optimizer with better settings
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=2e-4, 
                           betas=(0.9, 0.999), eps=1e-8)
    
    # CosineAnnealingWarmRestarts for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler(device='cuda' if torch.cuda.is_available() else 'cpu', enabled=torch.cuda.is_available())
    
    # Best patience for 28 epochs
    best_iou = 0.0
    patience = 15
    patience_counter = 0
    train_losses, val_losses, val_ious = [], [], []
    class_names = ['Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes', 
                   'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 
                   'Landscape', 'Sky']
    epoch_class_ious = {name: [] for name in class_names}
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE, scaler)
        val_loss, val_iou, per_class_ious = validate(model, val_loader, criterion, DEVICE)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ious.append(val_iou)
        
        for idx, name in enumerate(class_names):
            epoch_class_ious[name].append(per_class_ious[idx])
        
        print(f"📈 Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        print(f"📚 LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            best_class_ious = per_class_ious
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_iou': best_iou,
            }, 'runs/best_model.pth')
            print(f"✅ Saved best model (IoU: {best_iou:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}")
                break
        
        scheduler.step()
    
    # Plot training curves
    os.makedirs('runs/train_stats', exist_ok=True)
    
    # 1. Training and Validation Loss
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('runs/train_stats/training_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    # 2. Per-Class IoU Curves
    plt.figure(figsize=(14, 8))
    for name, ious in epoch_class_ious.items():
        plt.plot(ious, label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('IoU', fontsize=12)
    plt.legend(fontsize=9, loc='best')
    plt.title('Per-Class IoU Over Epochs', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('runs/train_stats/iou_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    # 3. Dice Curves (approximated from IoU: Dice = 2*IoU/(1+IoU))
    plt.figure(figsize=(14, 8))
    for name, ious in epoch_class_ious.items():
        dice_scores = [2*iou/(1+iou) if iou > 0 else 0 for iou in ious]
        plt.plot(dice_scores, label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Dice Score', fontsize=12)
    plt.legend(fontsize=9, loc='best')
    plt.title('Per-Class Dice Score Over Epochs', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('runs/train_stats/dice_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    # 4. All Metrics Combined
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Loss curves
    axes[0, 0].plot(train_losses, label='Train', linewidth=2)
    axes[0, 0].plot(val_losses, label='Val', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('Loss', fontsize=11)
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].set_title('Training Loss', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Mean IoU
    axes[0, 1].plot(val_ious, color='green', linewidth=2)
    axes[0, 1].axhline(y=best_iou, color='r', linestyle='--', label=f'Best: {best_iou:.4f}')
    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('Mean IoU', fontsize=11)
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].set_title('Validation Mean IoU', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Per-class IoU (top 5)
    top_classes = ['Sky', 'Landscape', 'Dry Grass', 'Trees', 'Rocks']
    for name in top_classes:
        if name in epoch_class_ious:
            axes[1, 0].plot(epoch_class_ious[name], label=name, linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('IoU', fontsize=11)
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].set_title('Top 5 Classes IoU', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Per-class IoU (bottom 5)
    bottom_classes = ['Logs', 'Lush Bushes', 'Flowers', 'Ground Clutter', 'Dry Bushes']
    for name in bottom_classes:
        if name in epoch_class_ious:
            axes[1, 1].plot(epoch_class_ious[name], label=name, linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('IoU', fontsize=11)
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].set_title('Challenging Classes IoU', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('runs/train_stats/all_metrics_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    # 5. Save evaluation metrics
    with open('runs/train_stats/evaluation_metrics.txt', 'w') as f:
        f.write("TRAINING RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Best Validation IoU: {best_iou:.4f}\n")
        f.write(f"Total Epochs:        {len(train_losses)}\n")
        f.write("="*50 + "\n\n")
        f.write("Per-Class IoU (at best epoch):\n")
        f.write("-"*40 + "\n")
        for idx, name in enumerate(class_names):
            f.write(f"  {name:20s}: {best_class_ious[idx]:.4f}\n")
    
    print(f"\n{'='*60}")
    print(f"🎉 Training Complete!")
    print(f"{'='*60}")
    print(f"🏆 Best Validation IoU: {best_iou:.4f}")
    print(f"📊 Total Epochs: {len(train_losses)}")
    print(f"💾 Model saved: runs/best_model.pth")
    print(f"📈 Reports saved in: runs/train_stats/")
    print(f"   - training_curves.png")
    print(f"   - iou_curves.png")
    print(f"   - dice_curves.png")
    print(f"   - all_metrics_curves.png")
    print(f"   - evaluation_metrics.txt")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
