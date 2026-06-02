"""
P0 Fix: Direct weighted-sum fusion (no MLP, no EMD, no distribution head).
ResNet-50 backbone, 80 epochs.
Goal: prove that branch predictions CAN aggregate into a reliable final score
when the overfitting fusion MLP is removed.
"""
import torch, torch.nn as nn, sys, os
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ada_dega_model import *

def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    # ImageNet normalization for ResNet
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # AADB dataset with z-score normalization
    aadb_dir = r'C:\Users\14397\Downloads\Compressed\AADB\AADB'
    train_ds = AADBDataset(aadb_dir, split='train', transform=transform)
    norm_stats = (train_ds.target_mean, train_ds.target_std)
    val_ds   = AADBDataset(aadb_dir, split='val',   transform=transform, norm_stats=norm_stats)
    test_ds  = AADBDataset(aadb_dir, split='test',  transform=transform, norm_stats=norm_stats)
    print(f'AADB: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}')

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # ── Model: ResNet-50 (30.2M, fast to train) ──
    model = AdaDEGA(backbone='resnet50')
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model: ResNet-50 | Params: {n_params:.1f}M | Fusion: direct weighted sum (P0)')

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    # ── Cosine Warm Restart ──
    ext_scheduler = CosineWarmRestartScheduler(
        optimizer, warmup_epochs=10, base_lr=1e-4,
        cycle_epochs=25, min_lr=1e-6, decay_per_cycle=0.6
    )

    # ── SWA ──
    swa = SWAModel(model, start_epoch=35)

    print('Starting: ResNet-50 + P0 fix (direct weighted sum, 80 epochs)...')
    print('-' * 60)

    best_model = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=80,
        lr=1e-4,
        weight_decay=0.01,
        ortho_weight=0.05,
        ortho_warmup_epochs=15,
        ortho_target=0.05,
        contrast_weight=0.05,
        rank_weight=0.02,
        rank_warmup_epochs=15,
        rank_target=0.02,
        entropy_weight=0.005,
        warmup_epochs=10,
        patience=60,
        use_amp=True,
        use_multi_gpu=False,
        use_compile=False,
        grad_accum_steps=1,
        mixup_alpha=0.1,
        max_grad_norm=1.0,
        use_ema=True,
        ema_decay=0.999,
        ext_scheduler=ext_scheduler,
        ext_optimizer=optimizer,
        swa=swa,
        device=device,
        save_path='best_model_p0_fix.pth',
        plot_dir='training_plots_p0_fix',
    )

    print('Done! P0 fix training complete.')
    print(f'Best SRCC from checkpoint: check training log above')

if __name__ == '__main__':
    main()
