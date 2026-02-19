import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from dataset import TestDataset
import os
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from PIL import Image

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
    
    return ious, np.nanmean(ious)

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

def colorize_mask(mask, num_classes=10):
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))[:, :3]
    h, w = mask.shape
    rgb = np.zeros((h, w, 3))
    for cls in range(num_classes):
        rgb[mask == cls] = colors[cls]
    return rgb

def test_time_augmentation(model, image, device):
    """TTA for better accuracy"""
    preds = []
    
    # Original
    with torch.no_grad():
        pred = model(image)
        preds.append(torch.softmax(pred, dim=1))
    
    # Horizontal flip
    with torch.no_grad():
        pred = model(torch.flip(image, dims=[3]))
        pred = torch.flip(pred, dims=[3])
        preds.append(torch.softmax(pred, dim=1))
    
    # Vertical flip
    with torch.no_grad():
        pred = model(torch.flip(image, dims=[2]))
        pred = torch.flip(pred, dims=[2])
        preds.append(torch.softmax(pred, dim=1))
    
    # Average predictions
    final_pred = torch.stack(preds).mean(dim=0)
    return final_pred

def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_TTA = True  # Test Time Augmentation for +2-3% IoU
    
    print(f"🚀 Using device: {DEVICE}")
    print(f"🔬 Test Time Augmentation: {'Enabled' if USE_TTA else 'Disabled'}")
    
    # Load test dataset
    test_dataset = TestDataset(root_dir='../Offroad_Segmentation_testImages')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    print(f"📁 Test samples: {len(test_dataset)}")
    
    # Load model - MUST match training architecture
    model = smp.DeepLabV3Plus(
        encoder_name='resnet101',
        encoder_weights='imagenet',
        in_channels=3,
        classes=10,
        activation=None
    ).to(DEVICE)
    
    checkpoint = torch.load('runs/best_model.pth', map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Loaded best model (Best Val IoU: {checkpoint['best_iou']:.4f})")
    
    os.makedirs('runs/predictions/masks', exist_ok=True)
    os.makedirs('runs/predictions/masks_color', exist_ok=True)
    os.makedirs('runs/predictions/comparisons', exist_ok=True)
    
    # Run inference
    all_ious = []
    class_ious = [[] for _ in range(10)]
    comparison_indices = [0, 250, 500, 750, 1000]  # Sample indices for comparisons
    
    print("\n🔍 Running inference...")
    
    with torch.no_grad():
        for idx, (images, masks, img_names) in enumerate(tqdm(test_loader, desc='Testing')):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            # Use TTA if enabled
            if USE_TTA:
                outputs = test_time_augmentation(model, images, DEVICE)
                preds = torch.argmax(outputs, dim=1)
            else:
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
            
            # Calculate IoU
            per_class_iou, mean_iou = calculate_iou(preds, masks)
            all_ious.append(mean_iou)
            
            for cls, iou in enumerate(per_class_iou):
                if not np.isnan(iou):
                    class_ious[cls].append(iou)
            
            # Save raw prediction mask
            pred_mask = preds[0].cpu().numpy().astype(np.uint8)
            pred_img = Image.fromarray(pred_mask)
            img_name = img_names[0].replace('.png', '')
            pred_img.save(f'runs/predictions/masks/{img_name}.png')
            
            # Save colored mask
            pred_colored = colorize_mask(pred_mask)
            pred_colored_img = Image.fromarray((pred_colored * 255).astype(np.uint8))
            pred_colored_img.save(f'runs/predictions/masks_color/{img_name}.png')
            
            # Save comparison for sample images
            if idx in comparison_indices or idx < 5:
                img = denormalize(images[0].cpu()).permute(1, 2, 0).numpy()
                img = np.clip(img, 0, 1)
                
                gt_mask = masks[0].cpu().numpy()
                gt_colored = colorize_mask(gt_mask)
                
                # Create visualization
                fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                
                axes[0].imshow(img)
                axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
                axes[0].axis('off')
                
                axes[1].imshow(gt_colored)
                axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
                axes[1].axis('off')
                
                axes[2].imshow(pred_colored)
                axes[2].set_title(f'Prediction (IoU: {mean_iou:.3f})', fontsize=14, fontweight='bold')
                axes[2].axis('off')
                
                plt.tight_layout()
                plt.savefig(f'runs/predictions/comparisons/sample_{idx}_comparison.png', 
                           dpi=200, bbox_inches='tight')
                plt.close()
    
    # Calculate final metrics
    final_mean_iou = np.mean(all_ious)
    final_std_iou = np.std(all_ious)
    
    class_names = ['Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes', 
                   'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 
                   'Landscape', 'Sky']
    
    print("\n" + "="*70)
    print("🎯 FINAL TEST RESULTS")
    print("="*70)
    print(f"📊 Mean IoU:     {final_mean_iou:.4f} ± {final_std_iou:.4f}")
    print(f"📈 Median IoU:   {np.median(all_ious):.4f}")
    print(f"🔝 Best IoU:     {np.max(all_ious):.4f}")
    print(f"📉 Worst IoU:    {np.min(all_ious):.4f}")
    print("="*70)
    print("\n📋 Per-Class IoU:")
    print("-"*70)
    
    class_results = []
    for cls, name in enumerate(class_names):
        if class_ious[cls]:
            cls_iou = np.mean(class_ious[cls])
            cls_std = np.std(class_ious[cls])
            class_results.append((name, cls_iou, cls_std))
            status = "🔥" if cls_iou > 0.75 else "✅" if cls_iou > 0.60 else "⚠️"
            print(f"{status} {name:20s}: {cls_iou:.4f} ± {cls_std:.4f}")
        else:
            print(f"❌ {name:20s}: N/A")
    
    print("="*70)
    
    # Save detailed metrics
    with open('runs/predictions/evaluation_metrics.txt', 'w') as f:
        f.write("EVALUATION RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Mean IoU:          {final_mean_iou:.4f}\n")
        f.write("="*50 + "\n\n")
        f.write("Per-Class IoU:\n")
        f.write("-"*40 + "\n")
        for name, iou, std in class_results:
            f.write(f"  {name:20s}: {iou:.4f}\n")
    
    # Create bar chart
    plt.figure(figsize=(12, 6))
    names = [r[0] for r in class_results]
    ious = [r[1] for r in class_results]
    colors = ['#ff6b6b' if iou < 0.6 else '#ffd93d' if iou < 0.75 else '#6bcf7f' for iou in ious]
    
    bars = plt.bar(names, ious, color=colors, edgecolor='black', linewidth=1.5)
    plt.axhline(y=final_mean_iou, color='blue', linestyle='--', linewidth=2, label=f'Mean: {final_mean_iou:.3f}')
    plt.xlabel('Class', fontsize=12, fontweight='bold')
    plt.ylabel('IoU', fontsize=12, fontweight='bold')
    plt.title('Per-Class IoU Performance', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.legend(fontsize=10)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('runs/predictions/per_class_metrics.png', dpi=200, bbox_inches='tight')
    
    print(f"\n💾 Saved results:")
    print(f"   📄 runs/predictions/evaluation_metrics.txt")
    print(f"   📊 runs/predictions/per_class_metrics.png")
    print(f"   🎭 runs/predictions/masks/ (1002 raw masks)")
    print(f"   🌈 runs/predictions/masks_color/ (1002 colored masks)")
    print(f"   🖼️  runs/predictions/comparisons/ (sample comparisons)")
    print("="*70)

if __name__ == '__main__':
    main()
