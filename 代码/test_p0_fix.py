"""
P0 fix model test evaluation — load best checkpoint and evaluate on AADB test set.
Includes bootstrap 95% CI for SRCC/PLCC.
"""
import torch, sys, os, json
from torch.utils.data import DataLoader
import numpy as np
try:
    from scipy.stats import spearmanr, pearsonr
except ImportError:
    spearmanr, pearsonr = None, None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ada_dega_model import *


def bootstrap_ci(preds, truths, metric_fn, n_bootstrap=10000, alpha=0.05):
    """Compute bootstrap 95% confidence interval for a correlation metric."""
    preds, truths = np.asarray(preds), np.asarray(truths)
    n = len(preds)
    rng = np.random.RandomState(42)
    estimates = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        val, _ = metric_fn(preds[idx], truths[idx])
        estimates.append(float(val))
    estimates = np.sort(estimates)
    lower = estimates[int((alpha / 2) * n_bootstrap)]
    upper = estimates[int((1 - alpha / 2) * n_bootstrap)]
    point = float(metric_fn(preds, truths)[0])
    return point, lower, upper

@torch.no_grad()
def validate_with_preds(model, loader, criterion, device):
    """Like validate() but also returns raw predictions for bootstrap CI."""
    from collections import defaultdict
    model.eval()
    metrics = defaultdict(float)
    all_preds_final, all_preds_attrs, all_targets = [], [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images, return_details=True)
        loss, loss_dict = criterion(outputs, targets, model)
        for k, v in loss_dict.items():
            metrics[k] += v.item() * images.size(0)
        all_preds_final.append(outputs["final_score"].cpu())
        all_preds_attrs.append(outputs["attr_scores"].cpu())
        all_targets.append(targets.cpu())

    n = len(loader.dataset)
    loss_metrics = {k: v / n for k, v in metrics.items()}
    preds_final = torch.cat(all_preds_final).numpy()
    preds_attrs = torch.cat(all_preds_attrs).numpy()
    truths = torch.cat(all_targets).numpy()
    truths_final = truths[:, NUM_ATTRS]
    truths_attrs = truths[:, :NUM_ATTRS]

    srcc_final, _ = spearmanr(preds_final, truths_final)
    lcc_final, _ = pearsonr(preds_final, truths_final)
    srcc_per_attr = [float(spearmanr(preds_attrs[:, i], truths_attrs[:, i])[0])
                     for i in range(NUM_ATTRS)]
    lcc_per_attr = [float(pearsonr(preds_attrs[:, i], truths_attrs[:, i])[0])
                    for i in range(NUM_ATTRS)]
    mse_final = float(((preds_final - truths_final) ** 2).mean())
    avg_srcc_attr = float(np.mean(srcc_per_attr))
    avg_lcc_attr = float(np.mean(lcc_per_attr))

    avg_cos_sim = 0.0
    all_feats = torch.stack([outputs[f"{n}_feat"] for n in ALL_ATTRS], dim=1)
    all_feats_norm = F.normalize(all_feats, dim=2)
    gram = torch.bmm(all_feats_norm, all_feats_norm.transpose(1, 2))
    mask = ~torch.eye(NUM_ATTRS, dtype=torch.bool, device=gram.device)
    avg_cos_sim = float(gram[:, mask].abs().mean().cpu())

    loss_metrics.update({
        "SRCC_final": srcc_final, "LCC_final": lcc_final,
        "MSE_final": mse_final, "SRCC_attr_avg": avg_srcc_attr,
        "LCC_attr_avg": avg_lcc_attr, "branch_cos_sim": avg_cos_sim,
    })
    for i, name in enumerate(ALL_ATTRS):
        loss_metrics[f"SRCC_{name}"] = srcc_per_attr[i]
        loss_metrics[f"LCC_{name}"] = lcc_per_attr[i]

    raw = {"preds_final": preds_final, "preds_attrs": preds_attrs,
           "truths_final": truths_final, "truths_attrs": truths_attrs}
    return loss_metrics, raw


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    # Data
    aadb_dir = r'C:\Users\14397\Downloads\Compressed\AADB\AADB'
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = AADBDataset(aadb_dir, split='train', transform=transform)
    norm_stats = (train_ds.target_mean, train_ds.target_std)
    test_ds = AADBDataset(aadb_dir, split='test', transform=transform, norm_stats=norm_stats)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    print(f'Test images: {len(test_ds)}')

    # Model
    model = AdaDEGA(backbone='resnet50')
    ckpt = torch.load('../checkpoint/best_model_p0_fix.pth', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    epoch = ckpt.get('epoch', '?')
    best_val_srcc = ckpt.get('best_srcc', ckpt.get('best_val_srcc', 0))
    print(f'Checkpoint epoch: {epoch}, best val SRCC: {best_val_srcc:.4f}')
    print(f'Params: {n_params:.1f}M')
    print(f'Fusion: direct weighted sum (P0 fix)')

    # Criterion for loss values
    criterion = AdaDEGALoss(ortho_weight=0.05, contrast_weight=0.05, rank_weight=0.02, entropy_weight=0.005)

    # Evaluate with raw predictions for bootstrap CI
    metrics, raw = validate_with_preds(model, test_loader, criterion, device)

    # Bootstrap 95% CI for final score SRCC and PLCC
    srcc_point, srcc_lo, srcc_hi = bootstrap_ci(
        raw["preds_final"], raw["truths_final"], spearmanr)
    plcc_point, plcc_lo, plcc_hi = bootstrap_ci(
        raw["preds_final"], raw["truths_final"], pearsonr)
    print(f'\n  Bootstrap 95% CI (n=10000):')
    print(f'  SRCC: {srcc_point:.4f}  [{srcc_lo:.4f}, {srcc_hi:.4f}]')
    print(f'  PLCC: {plcc_point:.4f}  [{plcc_lo:.4f}, {plcc_hi:.4f}]')

    # Bootstrap CI for per-attribute SRCC
    attr_srcc_cis = {}
    for i, name in enumerate(ALL_ATTRS):
        point, lo, hi = bootstrap_ci(
            raw["preds_attrs"][:, i], raw["truths_attrs"][:, i], spearmanr)
        attr_srcc_cis[name] = {"point": float(point), "ci_lower": float(lo), "ci_upper": float(hi)}
        print(f'    {name:<28s} SRCC={point:+.4f}  [{lo:+.4f}, {hi:+.4f}]')

    # Fusion weights
    contributions = torch.softmax(model.fusion_weights / torch.clamp(model.fusion_temperature, 0.8, 2.0), dim=0)
    weights = {name: float(contributions[i]) for i, name in enumerate(ALL_ATTRS)}

    # Print results
    print(f'\n{"="*60}')
    print(f'  TEST SET RESULTS: Ada-DEGA P0 Fix (ResNet-50)')
    print(f'{"="*60}')
    print(f'  SRCC={metrics["SRCC_final"]:.4f}  PLCC={metrics["LCC_final"]:.4f}  MSE={metrics["MSE_final"]:.4f}')
    print(f'  Branch cos_sim: {metrics["branch_cos_sim"]:.4f}')

    # Per-attribute
    attr_srccs = {}
    for name in ALL_ATTRS:
        srcc = metrics[f'SRCC_{name}']
        w = weights[name]
        group = 'L' if name in LOW_LEVEL_ATTRS else 'H'
        print(f'    {name:<28s} SRCC={srcc:+.4f}  w={w:.4f} [{group}]')
        attr_srccs[name] = srcc

    print(f'  Avg Attr SRCC: {metrics["SRCC_attr_avg"]:.4f}')

    # Sorted by weight
    print(f'\n  Learned Fusion Weights (sorted):')
    sorted_items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    for name, w in sorted_items:
        group = 'L' if name in LOW_LEVEL_ATTRS else 'H'
        print(f'    {name:<28s} {w:.4f} (SRCC={attr_srccs[name]:+.4f}) [{group}]')

    low_total = sum(weights[n] for n in LOW_LEVEL_ATTRS)
    high_total = sum(weights[n] for n in HIGH_LEVEL_ATTRS)
    print(f'  Low={low_total:.4f}  High={high_total:.4f}')

    # Save
    results = {
        'model': 'Ada-DEGA P0 Fix (ResNet-50)',
        'checkpoint_epoch': epoch,
        'best_val_srcc': best_val_srcc,
        'params_M': n_params,
        'fusion': 'direct weighted sum',
        'test_SRCC': float(metrics['SRCC_final']),
        'test_PLCC': float(metrics['LCC_final']),
        'test_MSE': float(metrics['MSE_final']),
        'attr_SRCC_avg': float(metrics['SRCC_attr_avg']),
        'branch_cos_sim': float(metrics['branch_cos_sim']),
        'bootstrap_SRCC_95ci': [float(srcc_lo), float(srcc_hi)],
        'bootstrap_PLCC_95ci': [float(plcc_lo), float(plcc_hi)],
        'per_attribute': {
            name: {
                'SRCC': float(metrics[f'SRCC_{name}']),
                'SRCC_95ci': [attr_srcc_cis[name]['ci_lower'], attr_srcc_cis[name]['ci_upper']],
                'weight': weights[name],
            } for name in ALL_ATTRS
        },
        'fusion_weights': weights,
        'low_total_weight': low_total,
        'high_total_weight': high_total,
    }
    save_path = 'test_results_p0_fix.json'
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\nSaved: {save_path}')

if __name__ == '__main__':
    main()
