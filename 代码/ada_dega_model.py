import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Dict, Tuple, Optional, List
import os
import warnings
from collections import defaultdict
from scipy.io import loadmat
import numpy as np

# Visualization imports
import matplotlib
matplotlib.use("TkAgg")  # interactive backend with popup window support
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════════════
# AADB 11 attribute definitions
# ═══════════════════════════════════════════════════════════════════════════

# All 11 AADB aesthetic attributes, grouped by feature source.
# Low-level (192d): color/texture/lighting/technical attributes
# High-level (768d): composition/layout/content attributes

LOW_LEVEL_ATTRS = [
    "color_harmony",
    "vivid_color",
    "good_lighting",
    "motion_blur",
    "shallow_depth_of_field",
]

HIGH_LEVEL_ATTRS = [
    "rule_of_thirds",
    "balancing_element",
    "repetition",
    "symmetry",
    "interesting_content",
    "object_emphasis",
]

ALL_ATTRS = LOW_LEVEL_ATTRS + HIGH_LEVEL_ATTRS
NUM_ATTRS = len(ALL_ATTRS)  # 11

# P0 fix: Removed distribution prediction (N_BINS/BIN_MIN/BIN_MAX/BIN_CENTERS).
# Final score now computed via direct softmax-weighted sum of attribute scores
# instead of MLP→distribution→expected value. See forward() and AdaDEGALoss.


# ═══════════════════════════════════════════════════════════════════════════
# Model components
# ═══════════════════════════════════════════════════════════════════════════


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y


class MultiScaleFeatureExtractor(nn.Module):
    """
    Multi-scale feature extraction from ResNet or ViT backbone.

    ResNet-18:  low 192-dim (64+128),     high 768-dim (256+512)
    ResNet-50:  low 768-dim (256+512),    high 3072-dim (1024+2048)
    ViT-B/16:   low 384-dim (cls token),  high 768-dim (last transformer block)
    """

    _CHANNELS = {
        "resnet18": (64, 128, 256, 512),
        "resnet50": (256, 512, 1024, 2048),
    }
    _VIT_BACKBONES = {"vit_b16", "vit_b32", "vit_l16"}

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone

        if backbone in self._VIT_BACKBONES:
            self._init_vit(backbone, pretrained)
        else:
            self._init_resnet(backbone, pretrained)

    def _init_vit(self, backbone: str, pretrained: bool):
        # ViT feature extraction using intermediate transformer blocks
        if backbone == "vit_b16":
            weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            vit = models.vit_b_16(weights=weights)
            embed_dim = 768
            num_layers = 12
        elif backbone == "vit_b32":
            weights = models.ViT_B_32_Weights.IMAGENET1K_V1 if pretrained else None
            vit = models.vit_b_32(weights=weights)
            embed_dim = 768
            num_layers = 12
        elif backbone == "vit_l16":
            weights = models.ViT_L_16_Weights.IMAGENET1K_V1 if pretrained else None
            vit = models.vit_l_16(weights=weights)
            embed_dim = 1024
            num_layers = 24
        else:
            raise ValueError(f"Unknown ViT: {backbone}")

        self.conv_proj = vit.conv_proj
        self.class_token = vit.class_token
        self.positional_embedding = vit.encoder.pos_embedding
        self.encoder = vit.encoder
        self.vit_hidden_dim = embed_dim

        # Low features: from mid-layer (layer 6 for vit_b, layer 12 for vit_l)
        self.mid_layer_idx = num_layers // 2
        # High features: from final encoder output
        self.low_dim = embed_dim
        self.high_dim = embed_dim
        self._is_vit = True

    def _init_resnet(self, backbone: str, pretrained: bool):
        ch = self._CHANNELS[backbone]
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet18(weights=weights)
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.se_conv4 = SEBlock(ch[2])
        self.se_conv5 = SEBlock(ch[3])
        self.low_dim = ch[0] + ch[1]
        self.high_dim = ch[2] + ch[3]
        self._is_vit = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._is_vit:
            return self._forward_vit(x)
        return self._forward_resnet(x)

    def _forward_vit(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        x = self.conv_proj(x)
        x = x.flatten(2).permute(0, 2, 1)  # (B, num_patches, embed_dim)
        cls_tokens = self.class_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.positional_embedding

        # Pass through encoder blocks, capturing mid & final features
        mid_feat = None
        for i, block in enumerate(self.encoder.layers):
            x = block(x)
            if i == self.mid_layer_idx - 1:
                mid_feat = x[:, 1:].mean(dim=1)  # patch tokens mean → low features (spatial)

        high_feat = x[:, 0]  # CLS token at final layer → high features
        if mid_feat is None:
            mid_feat = high_feat
        return mid_feat, high_feat

    def _forward_resnet(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        low_f1 = F.adaptive_avg_pool2d(f1, 1).flatten(1)
        low_f2 = F.adaptive_avg_pool2d(f2, 1).flatten(1)
        low_features = torch.cat([low_f1, low_f2], dim=1)
        f3 = self.layer3(f2)
        f3 = self.se_conv4(f3)
        f4 = self.layer4(f3)
        f4 = self.se_conv5(f4)
        high_f3 = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        high_f4 = F.adaptive_avg_pool2d(f4, 1).flatten(1)
        high_features = torch.cat([high_f3, high_f4], dim=1)
        return low_features, high_features


class AestheticBranch(nn.Module):
    """
    Single aesthetic attribute branch with strong regularization.
    Returns (score, 128-dim penultimate feature) for orthogonal constraint.
    """

    def __init__(self, in_features: int, hidden_dim: int = 256, dropout: float = 0.4):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc2 = nn.Linear(hidden_dim // 2, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.fc1(x)
        score = self.fc2(feat).squeeze(-1)
        return score, feat


class AdaDEGA(nn.Module):
    """
    Ada-DEGA: Adaptive Design-prior Embedded and feature-Decoupled
    Explainable Image Aesthetic Assessment Framework.

    11-branch architecture covering all AADB aesthetic attributes:
      - Color/texture/lighting (low-level features): color_harmony, vivid_color,
        good_lighting, motion_blur, shallow_depth_of_field
      - Composition/layout/content (high-level features): rule_of_thirds,
        balancing_element, repetition, symmetry, interesting_content, object_emphasis

    Features homoscedastic uncertainty loss and orthogonal decoupling
    to ensure each branch learns a distinct aesthetic principle.
    """

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone = MultiScaleFeatureExtractor(backbone=backbone, pretrained=pretrained)
        low_dim = self.backbone.low_dim
        high_dim = self.backbone.high_dim

        # 5 low-level branches (color/texture/lighting/technical)
        self.low_branches = nn.ModuleDict({
            name: AestheticBranch(in_features=low_dim) for name in LOW_LEVEL_ATTRS
        })
        # 6 high-level branches (composition/layout/content)
        self.high_branches = nn.ModuleDict({
            name: AestheticBranch(in_features=high_dim) for name in HIGH_LEVEL_ATTRS
        })

        # Per-attribute homoscedastic uncertainty log-variances
        # Init to 0.0 (precision=1.0) — balanced MSE weight, clamp in loss prevents explosion
        self.log_var_attrs = nn.Parameter(torch.zeros(NUM_ATTRS))
        # Final fused score log-variance
        self.log_var_final = nn.Parameter(torch.zeros(1))

        # Learnable fusion weights with temperature for sharpness control
        # Random init breaks symmetry so each weight gets a distinct gradient signal
        self.fusion_weights = nn.Parameter(torch.randn(NUM_ATTRS) * 0.5)
        self.fusion_temperature = nn.Parameter(torch.tensor(1.0))  # >1=softer, <1=sharper

        # P0 fix: Removed dist_head MLP (was source of overfitting).
        # Final score = direct softmax-weighted sum of 11 attribute scores.
        # This eliminates ~1000 fusion parameters → no overfitting, fully interpretable.

    def forward(
        self, x: torch.Tensor, return_details: bool = False
    ) -> Dict[str, torch.Tensor]:
        low_features, high_features = self.backbone(x)

        scores = {}
        features = {}

        for name in LOW_LEVEL_ATTRS:
            s, f = self.low_branches[name](low_features)
            scores[name] = s
            features[name] = f

        for name in HIGH_LEVEL_ATTRS:
            s, f = self.high_branches[name](high_features)
            scores[name] = s
            features[name] = f

        # Stack all attribute scores: (B, 11)
        stacked = torch.stack([scores[n] for n in ALL_ATTRS], dim=1)

        # P0 fix: Direct weighted sum replaces MLP→distribution→expected value.
        # final_pred = Σ(α_i × s_i) — each attribute contributes exactly its learned weight.
        # No hidden parameters, fully interpretable, no overfitting surface.
        temp = torch.clamp(self.fusion_temperature, 0.8, 2.0)
        contributions = F.softmax(self.fusion_weights / temp, dim=0)
        final_pred = (stacked * contributions.unsqueeze(0)).sum(dim=1)  # (B,)

        result = {
            "final_score": final_pred,
            "attr_scores": stacked,
            "fusion_weights": contributions,
        }
        for i, name in enumerate(ALL_ATTRS):
            result[f"{name}_score"] = scores[name]
            result[f"{name}_contribution"] = contributions[i]

        if return_details:
            for name in ALL_ATTRS:
                result[f"{name}_feat"] = features[name]

        return result

    def get_log_vars(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (per-attr log variances, final score log variance)."""
        return self.log_var_attrs, self.log_var_final


class SimCLRProjectionHead(nn.Module):
    """SimCLR-style projection head for contrastive pretraining of the backbone."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


def simclr_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """
    NT-Xent loss for SimCLR contrastive learning.
    z1, z2: (B, D) normalized projections from two augmented views.
    """
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.mm(z, z.t()) / temperature  # (2B, 2B)
    # Positive pairs: (i, i+B) and (i+B, i)
    pos_mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    pos_mask = pos_mask.roll(B, dims=0) | pos_mask.roll(B, dims=1)
    pos_mask = pos_mask & ~torch.eye(2 * B, device=z.device, dtype=torch.bool)
    neg_mask = ~pos_mask & ~torch.eye(2 * B, device=z.device, dtype=torch.bool)

    exp_sim = sim.exp()
    pos_sum = (exp_sim * pos_mask.float()).sum(dim=1)
    neg_sum = (exp_sim * neg_mask.float()).sum(dim=1)
    loss = -torch.log(pos_sum / (pos_sum + neg_sum + 1e-8)).mean()
    return loss


# ═══════════════════════════════════════════════════════════════════════════
# Loss functions
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Fix 2: Attribute contrastive learning losses
# ═══════════════════════════════════════════════════════════════════════════


def attribute_contrastive_loss(
    features: torch.Tensor,
    attr_targets: torch.Tensor,
    temperature: float = 0.07,
    n_bins: int = 5,
) -> torch.Tensor:
    """
    Supervised contrastive loss for a single attribute.
    Pulls together features of samples with similar attribute scores,
    pushes apart those with dissimilar scores.

    Args:
        features: (B, D) L2-normalized feature vectors
        attr_targets: (B,) ground truth attribute scores
        temperature: softmax temperature
        n_bins: number of quantile bins for defining positive/negative
    Returns:
        scalar contrastive loss
    """
    B = features.size(0)
    if B < 4:
        return torch.tensor(0.0, device=features.device)

    # Discretize continuous scores into bins for positive/negative definition
    with torch.no_grad():
        sorted_vals, _ = attr_targets.sort()
        bin_size = max(1, B // n_bins)
        bin_ids = torch.zeros(B, dtype=torch.long, device=attr_targets.device)
        for b in range(n_bins):
            start = b * bin_size
            end = start + bin_size if b < n_bins - 1 else B
            thresholds = sorted_vals[start:end]
            if len(thresholds) > 0:
                in_bin = (attr_targets >= thresholds.min()) & (attr_targets <= thresholds.max())
                bin_ids[in_bin] = b

    # Compute cosine similarity matrix
    sim = torch.mm(features, features.t()) / temperature  # (B, B)

    # Positive mask: same bin, excluding self
    pos_mask = (bin_ids.unsqueeze(0) == bin_ids.unsqueeze(1)) & ~torch.eye(
        B, dtype=torch.bool, device=features.device
    )

    # InfoNCE loss
    exp_sim = sim.exp()
    pos_sum = (exp_sim * pos_mask.float()).sum(dim=1)
    all_sum = exp_sim.sum(dim=1) - exp_sim.diag()  # exclude self

    loss_per_sample = -torch.log((pos_sum + 1e-8) / (all_sum + 1e-8))
    valid = pos_mask.any(dim=1)
    if valid.sum() == 0:
        return torch.tensor(0.0, device=features.device)
    return loss_per_sample[valid].mean()


def attribute_ranking_loss(
    pred_scores: torch.Tensor,
    true_scores: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """
    Pairwise ranking loss: enforce correct relative ordering of attribute scores.
    For any pair (i,j) where true_i > true_j, we want pred_i > pred_j + margin.

    Both pred and true scores are batch-normalized to prevent loss explosion
    when the model outputs out-of-range scores early in training.
    """
    B = pred_scores.size(0)
    if B < 2:
        return torch.tensor(0.0, device=pred_scores.device)

    # Batch-normalize to prevent magnitude explosion from raw model outputs
    pred_scores = (pred_scores - pred_scores.mean()) / (pred_scores.std() + 1e-8)
    true_scores = (true_scores - true_scores.mean()) / (true_scores.std() + 1e-8)

    # Pairwise differences
    pred_diff = pred_scores.unsqueeze(0) - pred_scores.unsqueeze(1)  # (B, B)
    true_diff = true_scores.unsqueeze(0) - true_scores.unsqueeze(1)

    # Only consider pairs where true difference is significant
    sign_mask = true_diff.abs() > 0.05
    if not sign_mask.any():
        return torch.tensor(0.0, device=pred_scores.device)

    target_sign = true_diff.sign()
    loss = F.relu(margin - target_sign * pred_diff)
    return loss[sign_mask].mean()


def orthogonal_decoupling_loss(features: List[torch.Tensor]) -> torch.Tensor:
    """
    Orthogonal decoupling loss for N feature vectors.
    Minimizes squared cosine similarity between all pairs of normalized features,
    encouraging each branch to learn independent representations.

    Args:
        features: list of N tensors, each (B, D)
    Returns:
        scalar loss = mean over all pairs of (cos_sim^2)
    """
    n = len(features)
    if n < 2:
        return torch.tensor(0.0, device=features[0].device)

    # Stack to (B, n, D) with L2-normalized features
    norms = torch.stack([F.normalize(f, dim=1) for f in features], dim=1)

    # Batch gram matrix: (B, n, n)
    gram = torch.bmm(norms, norms.transpose(1, 2))

    # Sum of squared off-diagonal cosines, averaged over batch
    mask = ~torch.eye(n, dtype=torch.bool, device=gram.device)
    return gram[:, mask].pow(2).mean()


def uncertainty_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    log_var: torch.Tensor,
) -> torch.Tensor:
    """
    Homoscedastic uncertainty-weighted MSE loss.
    L = 0.5 * exp(-log_var) * MSE + 0.5 * log_var
    Clamp log_var to [-3, 5] to keep precision in [~0.007, ~20].
    """
    log_var = torch.clamp(log_var, -3.0, 5.0)
    precision = torch.exp(-log_var)
    mse = F.mse_loss(pred, target, reduction="mean")
    return 0.5 * precision * mse + 0.5 * log_var


# P0 fix: Removed emd_loss() and score_to_distribution().
# Final score now uses uncertainty-weighted MSE directly — no distribution middleman.


class AdaDEGALoss(nn.Module):
    """
    Combined loss with attribute contrastive learning (Fix 2):
      - Uncertainty-weighted MSE for each of 11 attribute scores
      - Uncertainty-weighted MSE for the final fused score
      - Orthogonal decoupling across all 11 branch features
      - Attribute contrastive loss (per-attribute feature clustering)
      - Attribute ranking loss (pairwise score ordering)
    """

    def __init__(
        self,
        ortho_weight: float = 0.05,
        contrast_weight: float = 0.05,
        rank_weight: float = 0.02,
        contrast_temperature: float = 0.07,
        entropy_weight: float = 0.005,  # positive = penalize uniform (high-entropy) weights
    ):
        super().__init__()
        self.ortho_weight = ortho_weight
        self.contrast_weight = contrast_weight
        self.rank_weight = rank_weight
        self.contrast_temperature = contrast_temperature
        self.entropy_weight = entropy_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        model: AdaDEGA,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)

        t_attrs = targets[:, :NUM_ATTRS]
        t_overall = targets[:, NUM_ATTRS]

        log_var_attrs, log_var_final = model.get_log_vars()

        # Per-attribute uncertainty-weighted MSE
        attr_losses = {}
        total_attr_loss = 0.0
        for i, name in enumerate(ALL_ATTRS):
            loss_i = uncertainty_weighted_loss(
                outputs[f"{name}_score"], t_attrs[:, i], log_var_attrs[i]
            )
            attr_losses[name] = loss_i
            total_attr_loss = total_attr_loss + loss_i

        # P0 fix: Direct uncertainty-weighted MSE on weighted-sum final score.
        # EMD distribution matching removed — the dist_head MLP was the overfitting source.
        loss_final = uncertainty_weighted_loss(
            outputs["final_score"], t_overall, log_var_final
        )

        # Orthogonal decoupling
        loss_ortho = orthogonal_decoupling_loss(
            [outputs[f"{name}_feat"] for name in ALL_ATTRS]
        )

        # Attribute contrastive loss (Fix 2)
        loss_contrast = 0.0
        for i, name in enumerate(ALL_ATTRS):
            feat_norm = F.normalize(outputs[f"{name}_feat"], dim=1)
            loss_contrast = loss_contrast + attribute_contrastive_loss(
                feat_norm, t_attrs[:, i],
                temperature=self.contrast_temperature,
            )
        loss_contrast = loss_contrast / NUM_ATTRS

        # Attribute ranking loss (Fix 2)
        loss_rank = 0.0
        for i, name in enumerate(ALL_ATTRS):
            loss_rank = loss_rank + attribute_ranking_loss(
                outputs[f"{name}_score"], t_attrs[:, i]
            )
        loss_rank = loss_rank / NUM_ATTRS

        # Entropy penalty on fusion weights (Fix 3: discourage uniformity)
        contribs = outputs["fusion_weights"]  # already softmax-normalized
        eps = 1e-8
        entropy = -(contribs * (contribs + eps).log()).sum()
        loss_entropy = self.entropy_weight * entropy  # high entropy → higher loss

        total_loss = (
            total_attr_loss + loss_final
            + self.ortho_weight * loss_ortho
            + self.contrast_weight * loss_contrast
            + self.rank_weight * loss_rank
            + loss_entropy
        )

        loss_dict = {
            "total": total_loss,
            "final": loss_final,
            "ortho": loss_ortho,
            "contrast": loss_contrast,
            "rank": loss_rank,
            "entropy": loss_entropy,
        }
        loss_dict.update({f"attr_{name}": attr_losses[name] for name in ALL_ATTRS})

        return total_loss, loss_dict


# ═══════════════════════════════════════════════════════════════════════════
# AADB Dataset (actual format: attMat.mat + AADBinfo.mat + txt split files)
# ═══════════════════════════════════════════════════════════════════════════

AADB_MEAN = [0.485, 0.456, 0.406]
AADB_STD = [0.229, 0.224, 0.225]

# Mapping from attMat.mat column index -> model ALL_ATTRS index
# MAT columns: score(0), BalacingElements(1), ColorHarmony(2), Content(3),
#   DoF(4), Light(5), MotionBlur(6), Object(7), Repetition(8),
#   RuleOfThirds(9), Symmetry(10), VividColor(11)
# Model order: color_harmony, vivid_color, good_lighting, motion_blur,
#   shallow_depth_of_field, rule_of_thirds, balancing_element, repetition,
#   symmetry, interesting_content, object_emphasis
_MAT_COL_TO_MODEL_IDX = {
    2: 0,   # ColorHarmony  -> color_harmony
    11: 1,  # VividColor    -> vivid_color
    5: 2,   # Light         -> good_lighting
    6: 3,   # MotionBlur    -> motion_blur
    4: 4,   # DoF           -> shallow_depth_of_field
    9: 5,   # RuleOfThirds  -> rule_of_thirds
    1: 6,   # BalacingElements -> balancing_element
    8: 7,   # Repetition    -> repetition
    10: 8,  # Symmetry      -> symmetry
    3: 9,   # Content       -> interesting_content
    7: 10,  # Object        -> object_emphasis
}
_MAT_OVERALL_COL = 0  # Column for overall aesthetic score


def build_transforms(is_train: bool = True) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=AADB_MEAN, std=AADB_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=AADB_MEAN, std=AADB_STD),
        ])


class AADBDataset(Dataset):
    """
    PyTorch Dataset for the AADB dataset with 11 attribute scores.

    Expected directory structure:
        data_dir/
        ├── AADBinfo.mat              # train/test image name lists
        ├── imgListFiles_label/
        │   ├── attMat.mat            # pre-computed data matrices
        │   ├── imgListTrainRegression_score.txt
        │   ├── imgListTestRegression_score.txt
        │   └── imgListValidationRegression_score.txt
        └── datasetImages_warp256/    # 256x256 resized images
            ├── farm1_xxx.jpg
            └── ...

    Target scores are z-score normalized (mean ~0, std ~1, range ~[-1, 1]).
    Returns (image, targets) where targets is a 12-dim tensor:
      [attr_0, ..., attr_10, overall_score] in model attribute order.
    """

    def __init__(
        self,
        data_dir: str,
        image_subdir: str = "datasetImages_warp256",
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        norm_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        """
        Args:
            norm_stats: Optional (mean, std) tuple for z-score normalization.
                        If None and split='train', computes stats from training data.
                        For val/test, pass the train stats to apply same normalization.
        """
        import scipy.io as sio

        # --- Load pre-computed data matrix (attMat.mat) ---
        att_mat_path = os.path.join(data_dir, "imgListFiles_label", "attMat.mat")
        if not os.path.exists(att_mat_path):
            raise FileNotFoundError(
                f"attMat.mat not found at {att_mat_path}. "
                f"Download AADB from https://ics.uci.edu/~skong2/aesthetics.html"
            )
        att = sio.loadmat(att_mat_path)
        ds = att["dataset"]  # (1, 3) cell: Train, TestNew, Validation
        phase_names = [str(p[0]) for p in att["phaseNames"][0]]

        # Map split name to dataset index
        # attMat phases: Train(0)=8458, TestNew(1)=1000, Validation(2)=500
        # Standard split: train=8458, val=500, test=1000
        split_to_phase = {
            "train": 0,   # Train
            "val": 2,     # Validation (500 images)
            "test": 1,    # TestNew (1000 images)
        }
        if split not in split_to_phase:
            # Try exact phase name match
            for i, pname in enumerate(phase_names):
                if split.lower() in pname.lower():
                    split_to_phase[split] = i
                    break
            else:
                raise ValueError(
                    f"split must be one of {list(split_to_phase.keys())}, got {split}"
                )

        phase_idx = split_to_phase[split]
        data_mat = np.array(ds[0, phase_idx], dtype=np.float32)  # (N, 12)

        # --- Load image name lists ---
        info_mat_path = os.path.join(data_dir, "AADBinfo.mat")
        if not os.path.exists(info_mat_path):
            raise FileNotFoundError(f"AADBinfo.mat not found at {info_mat_path}")

        info = sio.loadmat(info_mat_path)

        # Get image names for each split
        label_dir = os.path.join(data_dir, "imgListFiles_label")

        if split == "train":
            name_list = [str(n[0]) for n in info["trainNameList"][0]]
            txt_path = os.path.join(label_dir, "imgListTrainRegression_score.txt")
        elif split == "test":
            # TestNew (1000 images) — use testNameList from AADBinfo.mat
            name_list = [str(n[0]) for n in info["testNameList"][0]]
            txt_path = os.path.join(label_dir, "imgListTestNewRegression_score.txt")
        else:  # val — Validation (500 images), load from txt
            txt_path = os.path.join(label_dir, "imgListValidationRegression_score.txt")
            name_list = []
            with open(txt_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        name_list.append(parts[0])

        # Sanity: name list length should match data matrix rows
        if len(name_list) != data_mat.shape[0]:
            # Try to reconcile — use txt file names as canonical
            if os.path.exists(txt_path):
                name_list = []
                with open(txt_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            name_list.append(parts[0])
            if len(name_list) != data_mat.shape[0]:
                print(
                    f"Warning: name list ({len(name_list)}) != data rows "
                    f"({data_mat.shape[0]}) for split '{split}'"
                )

        # --- Build reordered target array ---
        # MAT columns: [score, BalacingElements, ColorHarmony, Content, DoF,
        #   Light, MotionBlur, Object, Repetition, RuleOfThirds, Symmetry, VividColor]
        # Reorder to model order: [color_harmony, vivid_color, good_lighting,
        #   motion_blur, shallow_depth_of_field, rule_of_thirds, balancing_element,
        #   repetition, symmetry, interesting_content, object_emphasis, overall]
        n_samples = data_mat.shape[0]
        targets = np.zeros((n_samples, NUM_ATTRS + 1), dtype=np.float32)
        for mat_col, model_idx in _MAT_COL_TO_MODEL_IDX.items():
            targets[:, model_idx] = data_mat[:, mat_col]
        targets[:, NUM_ATTRS] = data_mat[:, _MAT_OVERALL_COL]  # overall score last

        # --- Z-score normalization ---
        self.target_mean = None
        self.target_std = None
        if norm_stats is not None:
            self.target_mean, self.target_std = norm_stats
        elif split == "train":
            self.target_mean = targets.mean(axis=0, keepdims=True)
            self.target_std = targets.std(axis=0, keepdims=True) + 1e-8
        if self.target_mean is not None:
            targets = (targets - self.target_mean) / self.target_std

        self.img_names = name_list
        self.targets = targets
        self.image_dir = os.path.join(data_dir, image_subdir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.img_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_name = self.img_names[idx]

        # Find image file (filenames in list are already the basename)
        img_path = os.path.join(self.image_dir, img_name)
        if not os.path.exists(img_path):
            # Try without extension variations (unlikely needed but safe)
            found = False
            for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
                candidate = os.path.join(self.image_dir, img_name + ext)
                if os.path.exists(candidate):
                    img_path = candidate
                    found = True
                    break
            if not found:
                raise FileNotFoundError(
                    f"Image not found: {img_name} in {self.image_dir}"
                )

        from PIL import Image
        image = Image.open(img_path).convert("RGB")

        targets = torch.from_numpy(self.targets[idx])

        if self.transform is not None:
            image = self.transform(image)

        return image, targets


# ═══════════════════════════════════════════════════════════════════════════
# AVA Dataset (255K images, overall aesthetic score only)
# ═══════════════════════════════════════════════════════════════════════════

class AVADataset(Dataset):
    """
    AVA 美学数据集，只提供整体审美评分（1-10 分的人数分布 → 加权均值）。

    AVA.txt 格式（每行 15 列）：
      col 1: 序号, col 2: 图片ID, col 3-12: 评分1-10的投票数,
      col 13-14: 语义标签ID (0=无), col 15: 挑战ID

    Split 文件：每行一个图片 ID，来自 aesthetics_image_lists/
      - generic_ls_train.jpgl (20000 张)
      - generic_test.jpgl (20000 张)

    Target: 归一化到 [0, 1] 的整体审美均值分（与 AADB 的 z-score 归一化不同，
    微调时会对齐）
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        score_range: Tuple[float, float] = (0.0, 1.0),
    ):
        import scipy.io as sio

        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, "image")
        self.transform = transform

        # --- 加载 AVA.txt ---
        ava_txt = os.path.join(data_dir, "AVA.txt")
        if not os.path.exists(ava_txt):
            raise FileNotFoundError(f"AVA.txt not found at {ava_txt}")

        data = np.loadtxt(ava_txt, dtype=np.float32)
        all_ids = data[:, 1].astype(int)
        rating_counts = data[:, 2:12]  # (N, 10)
        # 加权均值，归一化到指定范围
        weights = np.arange(1, 11, dtype=np.float32)
        raw_scores = (rating_counts * weights).sum(axis=1) / (rating_counts.sum(axis=1) + 1e-8)
        # raw_scores 在 [1, 10]，归一化到 score_range
        lo, hi = score_range
        norm_scores = lo + (raw_scores - 1.0) / 9.0 * (hi - lo)

        # --- 加载 split 文件 ---
        split_dir = os.path.join(data_dir, "aesthetics_image_lists")
        if split == "train":
            split_path = os.path.join(split_dir, "generic_ls_train.jpgl")
        elif split == "test":
            split_path = os.path.join(split_dir, "generic_test.jpgl")
        else:
            raise ValueError(f"split must be 'train' or 'test', got '{split}'")

        if not os.path.exists(split_path):
            raise FileNotFoundError(f"Split file not found: {split_path}")
        with open(split_path) as f:
            split_ids = set(int(line.strip()) for line in f if line.strip())

        # --- 筛选：在 split 中且图片存在 ---
        id_to_score = {}
        for img_id, score in zip(all_ids, norm_scores):
            if int(img_id) in split_ids:
                img_path = os.path.join(self.image_dir, f"{int(img_id)}.jpg")
                if os.path.exists(img_path):
                    id_to_score[int(img_id)] = float(score)

        self.ids = sorted(id_to_score.keys())
        self.scores = np.array([id_to_score[i] for i in self.ids], dtype=np.float32)
        print(f"AVA [{split}]: {len(self.ids)} images (filtered from {len(split_ids)} split IDs)")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        from PIL import Image
        import random as _random
        # 重试机制：AVA 数据集中有极少数损坏图片（约 0.01%），
        # 遇到时随机换一张正常图片
        for _ in range(10):
            try:
                img_path = os.path.join(self.image_dir, f"{self.ids[idx]}.jpg")
                image = Image.open(img_path).convert("RGB")
                if self.transform is not None:
                    image = self.transform(image)
                target = torch.tensor(self.scores[idx], dtype=torch.float32)
                return image, target
            except (OSError, IOError, SyntaxError):
                idx = _random.randint(0, len(self.ids) - 1)
        raise RuntimeError(
            f"Too many corrupt images in {self.image_dir}, cannot load any valid image"
        )


# ═══════════════════════════════════════════════════════════════════════════
# AVA 预训练模型（backbone + 简单回归头，训练完后 backbone 迁移到 Ada-DEGA）
# ═══════════════════════════════════════════════════════════════════════════

class AVAPretrainModel(nn.Module):
    """
    AVA 预训练回归模型：backbone 提取高低层特征 → 拼接 → MLP → 单一审美分。

    训练完成后调用 get_backbone_weights() 取出 backbone 参数，
    直接加载到 AdaDEGA.backbone 中完成迁移。
    """

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = MultiScaleFeatureExtractor(backbone=backbone, pretrained=pretrained)
        feat_dim = self.backbone.low_dim + self.backbone.high_dim
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),  # constrain output to [0,1] matching AVA score range
        )
        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self.backbone(x)
        feat = torch.cat([low, high], dim=1)
        return self.head(feat).squeeze(-1)

    def get_backbone_weights(self) -> Dict[str, torch.Tensor]:
        """返回 backbone 的状态字典，用于迁移到 AdaDEGA。"""
        return {k: v.clone() for k, v in self.backbone.state_dict().items()}


def create_aadb_dataloaders(
    data_dir: str,
    image_subdir: str = "datasetImages_warp256",
    batch_size: int = 64,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create train/val/test DataLoaders from an AADB data directory.

    Split convention (from attMat.mat):
      - train: 8458 images
      - val: 500 images
      - test: 1000 images

    Args:
        data_dir: path to directory containing AADBinfo.mat, imgListFiles_label/,
                  and datasetImages_warp256/
        image_subdir: subdirectory name containing the images
        batch_size: batch size
        num_workers: number of DataLoader workers

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_ds = AADBDataset(
        data_dir, image_subdir=image_subdir, split="train",
        transform=build_transforms(True),
    )
    norm_stats = (train_ds.target_mean, train_ds.target_std)
    val_ds = AADBDataset(
        data_dir, image_subdir=image_subdir, split="val",
        transform=build_transforms(False), norm_stats=norm_stats,
    )
    test_ds = AADBDataset(
        data_dir, image_subdir=image_subdir, split="test",
        transform=build_transforms(False), norm_stats=norm_stats,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(
        f"AADB loaded: train={len(train_ds)}, val={len(val_ds)}, "
        f"test={len(test_ds)}"
    )
    return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Regularization utilities (Fix 1: anti-overfitting)
# ═══════════════════════════════════════════════════════════════════════════


def mixup_data(
    images: torch.Tensor, targets: torch.Tensor, alpha: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """MixUp augmentation for regression: blend two samples and their targets."""
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    lam = max(lam, 1.0 - lam)  # enforce lam >= 0.5 for stability
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)
    mixed_images = lam * images + (1 - lam) * images[index]
    mixed_targets = lam * targets + (1 - lam) * targets[index]
    return mixed_images, mixed_targets, lam


class EMAModel:
    """Exponential Moving Average of model weights for better generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name].mul_(self.decay).add_(
                        param.data, alpha=1.0 - self.decay
                    )

    def apply_shadow(self):
        """Copy EMA weights back to model (for evaluation)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name])

    def restore(self, backup: Dict[str, torch.Tensor]):
        """Restore original weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(backup[name])


def setup_gpu(device: Optional[torch.device] = None) -> torch.device:
    """配置 GPU 环境并返回最佳可用设备。"""
    if device is not None:
        return device

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        # 清理 GPU 缓存
        torch.cuda.empty_cache()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} x{gpu_count} ({mem_gb:.1f} GB)")
        return torch.device("cuda")
    else:
        print("GPU 不可用，使用 CPU 训练")
        return torch.device("cpu")


def wrap_model(
    model: nn.Module,
    device: torch.device,
    use_multi_gpu: bool = True,
    use_compile: bool = False,
) -> nn.Module:
    """
    将模型包装到 GPU 上，可选多 GPU 和 torch.compile。

    Args:
        model: 原始模型
        device: 目标设备
        use_multi_gpu: 是否使用 DataParallel 包装多 GPU
        use_compile: 是否使用 torch.compile (PyTorch 2.0+)
    Returns:
        包装后的模型
    """
    model = model.to(device)

    if use_multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"  多 GPU (DataParallel): {torch.cuda.device_count()} 张卡")

    if use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  torch.compile: 已启用 (reduce-overhead 模式)")
        except Exception as e:
            print(f"  torch.compile 失败 (回退): {e}")

    return model


class WarmupScheduler:
    """
    Linear warmup + step decay.
    Warmup: lr 0 -> base_lr over `warmup_epochs`.
    Decay: multiply by `decay` every `step_epochs` after warmup.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 10,
        base_lr: float = 1e-4,
        step_epochs: int = 30,
        decay: float = 0.1,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.step_epochs = step_epochs
        self.decay = decay
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
        else:
            steps = (self.current_epoch - self.warmup_epochs - 1) // self.step_epochs
            lr = self.base_lr * (self.decay ** steps)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


class SWAModel:
    """Fix 4: Stochastic Weight Averaging — averages model snapshots to escape local minima."""

    def __init__(self, model: nn.Module, start_epoch: int = 30):
        self.model = model
        self.start_epoch = start_epoch
        self.n_averaged = 0
        self.swa_state: Dict[str, torch.Tensor] = {}
        self.enabled = False

    def step(self, epoch: int):
        if epoch >= self.start_epoch:
            self.enabled = True
            if self.n_averaged == 0:
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        self.swa_state[name] = param.data.clone().detach()
            else:
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        self.swa_state[name].mul_(self.n_averaged).add_(param.data).div_(
                            self.n_averaged + 1
                        )
            self.n_averaged += 1

    def apply(self):
        """Copy SWA weights back to model."""
        if self.n_averaged > 0:
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self.swa_state:
                    param.data.copy_(self.swa_state[name])


class CosineWarmRestartScheduler:
    """Fix 4: Cosine annealing with warm restarts to escape local minima."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 10,
        base_lr: float = 1e-4,
        cycle_epochs: int = 25,
        min_lr: float = 1e-6,
        decay_per_cycle: float = 0.7,
    ):
        import math
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.cycle_epochs = cycle_epochs
        self.min_lr = min_lr
        self.decay_per_cycle = decay_per_cycle
        self.current_epoch = 0

    def step(self):
        import math
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
        else:
            cycle = (self.current_epoch - self.warmup_epochs - 1) // self.cycle_epochs
            pos_in_cycle = (self.current_epoch - self.warmup_epochs - 1) % self.cycle_epochs
            cycle_max_lr = self.base_lr * (self.decay_per_cycle ** cycle)
            lr = self.min_lr + 0.5 * (cycle_max_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * pos_in_cycle / self.cycle_epochs)
            )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


class CosineWarmupScheduler:
    """
    Linear warmup + cosine annealing to zero.
    lr = base_lr * min(epoch/warmup, 1) * 0.5 * (1 + cos(pi * (epoch-warmup)/(total-warmup)))
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 10,
        base_lr: float = 1e-4,
        total_epochs: int = 100,
        min_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.current_epoch = 0

    def step(self):
        import math
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
        else:
            progress = (self.current_epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


def train_epoch(
    model: AdaDEGA,
    loader: DataLoader,
    criterion: AdaDEGALoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_accum_steps: int = 1,
    mixup_alpha: float = 0.2,
    max_grad_norm: float = 1.0,
    ema: Optional[EMAModel] = None,
) -> Dict[str, float]:
    model.train()
    metrics = defaultdict(float)

    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # MixUp augmentation
        if mixup_alpha > 0 and model.training:
            images, targets, _ = mixup_data(images, targets, mixup_alpha)

        use_amp = scaler is not None and device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images, return_details=True)
            loss, loss_dict = criterion(outputs, targets, model)
            loss = loss / grad_accum_steps

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            # Gradient clipping
            if max_grad_norm > 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # EMA update
            if ema is not None:
                ema.update()

        for k, v in loss_dict.items():
            metrics[k] += v.item() * images.size(0)

    # Handle incomplete accumulation batch
    if len(loader) % grad_accum_steps != 0:
        if max_grad_norm > 0:
            if use_amp:
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    n = len(loader.dataset)
    return {k: v / n for k, v in metrics.items()}


@torch.no_grad()
def validate(
    model: AdaDEGA,
    loader: DataLoader,
    criterion: AdaDEGALoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    metrics = defaultdict(float)
    all_preds_final = []
    all_preds_attrs = []
    all_targets = []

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
    preds_attrs = torch.cat(all_preds_attrs).numpy()       # (N, 11)
    truths = torch.cat(all_targets).numpy()                 # (N, 12)
    truths_final = truths[:, NUM_ATTRS]                     # (N,)
    truths_attrs = truths[:, :NUM_ATTRS]                    # (N, 11)

    try:
        from scipy.stats import spearmanr, pearsonr
        srcc_final, _ = spearmanr(preds_final, truths_final)
        lcc_final, _ = pearsonr(preds_final, truths_final)
        srcc_per_attr, lcc_per_attr = [], []
        for i in range(NUM_ATTRS):
            s, _ = spearmanr(preds_attrs[:, i], truths_attrs[:, i])
            l, _ = pearsonr(preds_attrs[:, i], truths_attrs[:, i])
            srcc_per_attr.append(float(s))
            lcc_per_attr.append(float(l))
    except ImportError:
        from scipy.stats import rankdata
        def _srcc(p, t):
            pr = rankdata(p).astype(float)
            tr = rankdata(t).astype(float)
            return float(np.corrcoef(pr, tr)[0, 1])
        def _lcc(p, t):
            return float(np.corrcoef(p, t)[0, 1])
        srcc_final = _srcc(preds_final, truths_final)
        lcc_final = _lcc(preds_final, truths_final)
        srcc_per_attr = [_srcc(preds_attrs[:, i], truths_attrs[:, i])
                         for i in range(NUM_ATTRS)]
        lcc_per_attr = [_lcc(preds_attrs[:, i], truths_attrs[:, i])
                        for i in range(NUM_ATTRS)]

    mse_final = float(((preds_final - truths_final) ** 2).mean())
    avg_srcc_attr = float(np.mean(srcc_per_attr))
    avg_lcc_attr = float(np.mean(lcc_per_attr))

    # Average pairwise absolute cosine similarity between branch features
    # (0 = perfectly decoupled, 1 = all branches identical, ~0.09 = random 128d)
    avg_cos_sim = 0.0
    if "color_harmony_feat" in outputs:
        all_feats = torch.stack([outputs[f"{n}_feat"] for n in ALL_ATTRS], dim=1)  # (B, 11, D)
        all_feats_norm = F.normalize(all_feats, dim=2)
        gram = torch.bmm(all_feats_norm, all_feats_norm.transpose(1, 2))  # (B, 11, 11)
        mask = ~torch.eye(NUM_ATTRS, dtype=torch.bool, device=gram.device)
        avg_cos_sim = float(gram[:, mask].abs().mean().cpu())

    loss_metrics.update({
        "SRCC_final": srcc_final,
        "LCC_final": lcc_final,
        "MSE_final": mse_final,
        "SRCC_attr_avg": avg_srcc_attr,
        "LCC_attr_avg": avg_lcc_attr,
        "branch_cos_sim": avg_cos_sim,
    })
    for i, name in enumerate(ALL_ATTRS):
        loss_metrics[f"SRCC_{name}"] = srcc_per_attr[i]
        loss_metrics[f"LCC_{name}"] = lcc_per_attr[i]

    return loss_metrics


# ═══════════════════════════════════════════════════════════════════════════
# Visualization module
# ═══════════════════════════════════════════════════════════════════════════


class TrainingVisualizer:
    """
    Real-time interactive training dashboard + auto-saved plots.

    Features:
      - Popup live window that updates dynamically each epoch (non-blocking).
      - Full-resolution dashboard saved to disk each epoch.
      - Comprehensive final summary saved at end of training.

    Live window layout (2×3, refreshed each epoch):
      1. Loss curves (train/val total + final)
      2. SRCC / LCC (final score + per-attr average)
      3. Learning rate
      4. Ortho loss
      5. Fusion weight contributions (all 11 attrs)
      6. Key metrics text panel (current numbers)
    """

    def __init__(
        self,
        save_dir: str = "./training_plots",
        figsize_live: Tuple[int, int] = (16, 9),
        figsize_save: Tuple[int, int] = (18, 12),
        dpi: int = 120,
        enable_live: bool = True,
    ):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.figsize_save = figsize_save
        self.dpi = dpi
        self.enable_live = enable_live

        # ── Metric history ──
        self.epochs: List[int] = []
        self.train_loss_total: List[float] = []
        self.train_loss_final: List[float] = []
        self.train_loss_ortho: List[float] = []
        self.val_loss_total: List[float] = []
        self.val_loss_final: List[float] = []
        self.val_srcc_final: List[float] = []
        self.val_lcc_final: List[float] = []
        self.val_mse_final: List[float] = []
        self.val_srcc_attr_avg: List[float] = []
        self.val_lcc_attr_avg: List[float] = []
        self.lr_history: List[float] = []
        self.fusion_weights_history: Dict[str, List[float]] = {
            name: [] for name in ALL_ATTRS
        }
        self.log_var_attrs_history: List[List[float]] = []
        self.log_var_final_history: List[float] = []
        self.attr_srcc_history: Dict[str, List[float]] = {
            name: [] for name in ALL_ATTRS
        }
        self.attr_lcc_history: Dict[str, List[float]] = {
            name: [] for name in ALL_ATTRS
        }
        self.attr_loss_history: Dict[str, List[float]] = {
            name: [] for name in ALL_ATTRS
        }

        self.best_epoch = 0
        self.best_srcc = -1.0
        self.style_colors = {
            "train": "#1f77b4",
            "val": "#ff7f0e",
            "srcc": "#2ca02c",
            "lcc": "#d62728",
            "lr": "#9467bd",
            "ortho": "#8c564b",
        }

        # ── Live window setup ──
        self._live_fig: Optional[plt.Figure] = None
        self._live_axes: Dict[str, plt.Axes] = {}
        self._live_lines: Dict[str, List] = {}  # mutable line refs for fast redraw
        self._live_cbar = None
        if enable_live:
            plt.ion()
            self._live_fig = plt.figure(figsize=figsize_live, dpi=dpi,
                                        facecolor="white")
            self._live_fig.canvas.manager.set_window_title(
                "Ada-DEGA Training — Live Dashboard"
            )
            self._build_live_layout()

    @staticmethod
    def _to_float(x) -> float:
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu())
        return float(x)

    # ─────────────────────────────────────────────────────────────────
    # Live window layout
    # ─────────────────────────────────────────────────────────────────

    def _build_live_layout(self):
        """Create the 2×3 live dashboard and store line references."""
        assert self._live_fig is not None
        gs = GridSpec(2, 3, figure=self._live_fig, hspace=0.38, wspace=0.30)

        # Panel 1: Loss
        ax1 = self._live_fig.add_subplot(gs[0, 0])
        (l1,) = ax1.plot([], [], "o-", color=self.style_colors["train"],
                         ms=3, lw=1.2, label="Train total")
        (l2,) = ax1.plot([], [], "s-", color=self.style_colors["val"],
                         ms=3, lw=1.2, label="Val total")
        (l3,) = ax1.plot([], [], "o--", color=self.style_colors["train"],
                         ms=2, lw=0.8, alpha=0.5, label="Train final")
        (l4,) = ax1.plot([], [], "s--", color=self.style_colors["val"],
                         ms=2, lw=0.8, alpha=0.5, label="Val final")
        l_best = ax1.axvline(x=0, color="red", ls=":", lw=1, label="Best")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
        ax1.set_title("Loss Curves", fontweight="bold")
        ax1.legend(fontsize=6, ncol=3); ax1.grid(True, alpha=0.3)
        self._live_axes["loss"] = ax1
        self._live_lines["loss"] = [l1, l2, l3, l4, l_best]

        # Panel 2: SRCC & LCC
        ax2 = self._live_fig.add_subplot(gs[0, 1])
        (l1,) = ax2.plot([], [], "o-", color=self.style_colors["srcc"],
                         ms=4, lw=1.5, label="SRCC (final)")
        (l2,) = ax2.plot([], [], "s-", color=self.style_colors["lcc"],
                         ms=4, lw=1.5, label="LCC (final)")
        (l3,) = ax2.plot([], [], "o--", color=self.style_colors["srcc"],
                         ms=3, lw=1.0, alpha=0.5, label="SRCC (attr avg)")
        (l4,) = ax2.plot([], [], "s--", color=self.style_colors["lcc"],
                         ms=3, lw=1.0, alpha=0.5, label="LCC (attr avg)")
        l_best2 = ax2.axvline(x=0, color="red", ls=":", lw=1)
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Correlation")
        ax2.set_title("SRCC / LCC", fontweight="bold")
        ax2.legend(fontsize=6, ncol=2); ax2.grid(True, alpha=0.3)
        self._live_axes["srcc"] = ax2
        self._live_lines["srcc"] = [l1, l2, l3, l4, l_best2]

        # Panel 3: Learning rate
        ax3 = self._live_fig.add_subplot(gs[0, 2])
        (l1,) = ax3.plot([], [], "D-", color=self.style_colors["lr"],
                         ms=3, lw=1.2)
        ax3.set_xlabel("Epoch"); ax3.set_ylabel("LR")
        ax3.set_title("Learning Rate", fontweight="bold")
        ax3.set_yscale("log"); ax3.grid(True, alpha=0.3)
        ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
        self._live_axes["lr"] = ax3
        self._live_lines["lr"] = [l1]

        # Panel 4: Ortho loss
        ax4 = self._live_fig.add_subplot(gs[1, 0])
        (l1,) = ax4.plot([], [], "o-", color=self.style_colors["ortho"],
                         ms=3, lw=1.2)
        ax4.set_xlabel("Epoch"); ax4.set_ylabel("Ortho Loss")
        ax4.set_title("Orthogonal Decoupling Loss", fontweight="bold")
        ax4.grid(True, alpha=0.3)
        self._live_axes["ortho"] = ax4
        self._live_lines["ortho"] = [l1]

        # Panel 5: Fusion weights
        ax5 = self._live_fig.add_subplot(gs[1, 1])
        cmap20 = plt.get_cmap("tab20")
        fw_lines = []
        for i, name in enumerate(ALL_ATTRS):
            (ln,) = ax5.plot([], [], "o-",
                            color=cmap20(i / max(NUM_ATTRS - 1, 1)),
                            ms=2, lw=1.0, label=name, alpha=0.85)
            fw_lines.append(ln)
        ax5.set_xlabel("Epoch"); ax5.set_ylabel("Contribution")
        ax5.set_title("Fusion Weight Contributions", fontweight="bold")
        ax5.legend(fontsize=4.5, ncol=3, loc="upper left")
        ax5.grid(True, alpha=0.3)
        self._live_axes["fusion"] = ax5
        self._live_lines["fusion"] = fw_lines

        # Panel 6: Text status panel
        ax6 = self._live_fig.add_subplot(gs[1, 2])
        ax6.axis("off")
        self._live_text = ax6.text(
            0.05, 0.95, "", transform=ax6.transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#F0F3F4", alpha=0.9),
        )
        ax6.set_title("Live Metrics", fontweight="bold")
        self._live_axes["text"] = ax6

        self._live_fig.suptitle(
            "Ada-DEGA Training — Live Dashboard  (Epoch 0)",
            fontsize=13, fontweight="bold", y=0.99,
        )
        self._live_fig.canvas.draw()
        plt.pause(0.01)

    # ─────────────────────────────────────────────────────────────────
    # Update
    # ─────────────────────────────────────────────────────────────────

    def update(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
        model: AdaDEGA,
    ):
        """Record metrics, refresh live window, and save dashboard to disk."""
        self.epochs.append(epoch)

        # --- Losses ---
        self.train_loss_total.append(self._to_float(train_metrics["total"]))
        self.train_loss_final.append(self._to_float(train_metrics["final"]))
        self.train_loss_ortho.append(self._to_float(train_metrics["ortho"]))
        self.val_loss_total.append(self._to_float(val_metrics["total"]))
        self.val_loss_final.append(self._to_float(val_metrics["final"]))

        # --- SRCC / LCC / MSE ---
        self.val_srcc_final.append(self._to_float(val_metrics["SRCC_final"]))
        self.val_lcc_final.append(self._to_float(val_metrics["LCC_final"]))
        self.val_mse_final.append(self._to_float(val_metrics["MSE_final"]))
        self.val_srcc_attr_avg.append(self._to_float(val_metrics["SRCC_attr_avg"]))
        self.val_lcc_attr_avg.append(self._to_float(val_metrics["LCC_attr_avg"]))

        # --- Learning rate ---
        self.lr_history.append(lr)

        # --- Per-attribute ---
        for name in ALL_ATTRS:
            self.attr_srcc_history[name].append(
                self._to_float(val_metrics.get(f"SRCC_{name}", 0)))
            self.attr_lcc_history[name].append(
                self._to_float(val_metrics.get(f"LCC_{name}", 0)))
            self.attr_loss_history[name].append(
                self._to_float(train_metrics.get(f"attr_{name}", 0)))

        # --- Fusion weights ---
        underlying = model.module if isinstance(model, nn.DataParallel) else model
        fw = underlying.fusion_weights.detach().cpu()
        temp_val = float(torch.clamp(underlying.fusion_temperature.detach().cpu(), 0.8, 2.0))
        contributions = F.softmax(fw / temp_val, dim=0)  # match model forward formula
        for i, name in enumerate(ALL_ATTRS):
            self.fusion_weights_history[name].append(self._to_float(contributions[i]))

        # --- Log variances ---
        lv_attrs, lv_final = underlying.get_log_vars()
        self.log_var_attrs_history.append([self._to_float(v) for v in lv_attrs])
        self.log_var_final_history.append(self._to_float(lv_final))

        # --- Best tracking ---
        if self.val_srcc_final[-1] > self.best_srcc:
            self.best_srcc = self.val_srcc_final[-1]
            self.best_epoch = epoch

        # Refresh live window (fast redraw via line data update)
        if self.enable_live and self._live_fig is not None:
            self._refresh_live(epoch)

        # Save full-resolution dashboard to disk
        self._save_dashboard(epoch)

    def _refresh_live(self, current_epoch: int):
        """Efficiently update live window by patching line data in-place."""
        ep = self.epochs

        # Panel 1: Loss
        ll = self._live_lines["loss"]
        ll[0].set_data(ep, self.train_loss_total)
        ll[1].set_data(ep, self.val_loss_total)
        ll[2].set_data(ep, self.train_loss_final)
        ll[3].set_data(ep, self.val_loss_final)
        ll[4].set_xdata([self.best_epoch, self.best_epoch])
        ax = self._live_axes["loss"]
        ax.relim(); ax.autoscale_view()

        # Panel 2: SRCC & LCC
        sl = self._live_lines["srcc"]
        sl[0].set_data(ep, self.val_srcc_final)
        sl[1].set_data(ep, self.val_lcc_final)
        sl[2].set_data(ep, self.val_srcc_attr_avg)
        sl[3].set_data(ep, self.val_lcc_attr_avg)
        sl[4].set_xdata([self.best_epoch, self.best_epoch])
        ax = self._live_axes["srcc"]
        ax.relim(); ax.autoscale_view()

        # Panel 3: LR
        self._live_lines["lr"][0].set_data(ep, self.lr_history)
        ax = self._live_axes["lr"]
        ax.relim(); ax.autoscale_view()

        # Panel 4: Ortho
        self._live_lines["ortho"][0].set_data(ep, self.train_loss_ortho)
        ax = self._live_axes["ortho"]
        ax.relim(); ax.autoscale_view()

        # Panel 5: Fusion weights
        fw_lines = self._live_lines["fusion"]
        for i, name in enumerate(ALL_ATTRS):
            fw_lines[i].set_data(ep, self.fusion_weights_history[name])
        ax = self._live_axes["fusion"]
        ax.relim(); ax.autoscale_view()

        # Panel 6: Text
        best_s = self.val_srcc_final[self.best_epoch - 1]
        best_l = self.val_lcc_final[self.best_epoch - 1]
        text_lines = [
            f"Epoch:  {current_epoch}",
            f"────────────────────",
            f"Best:   epoch {self.best_epoch}",
            f"SRCC:   {best_s:.4f}",
            f"LCC:    {best_l:.4f}",
            f"────────────────────",
            f"Train loss: {self.train_loss_total[-1]:.4f}",
            f"Val loss:   {self.val_loss_total[-1]:.4f}",
            f"Ortho:      {self.train_loss_ortho[-1]:.4f}",
            f"Attr SRCC:  {self.val_srcc_attr_avg[-1]:.4f}",
            f"Attr LCC:   {self.val_lcc_attr_avg[-1]:.4f}",
            f"LR:         {self.lr_history[-1]:.2e}",
            f"────────────────────",
            f"Top-3 Contributions:",
        ]
        sorted_attrs = sorted(
            ALL_ATTRS,
            key=lambda n: self.fusion_weights_history[n][-1],
            reverse=True,
        )
        for rank, name in enumerate(sorted_attrs[:3], 1):
            w = self.fusion_weights_history[name][-1]
            text_lines.append(f"  {rank}. {name}: {w:.3f}")
        self._live_text.set_text("\n".join(text_lines))

        # Update title and redraw
        self._live_fig.suptitle(
            f"Ada-DEGA Training — Live Dashboard  (Epoch {current_epoch})",
            fontsize=13, fontweight="bold", y=0.99,
        )
        self._live_fig.canvas.draw()
        self._live_fig.canvas.flush_events()
        plt.pause(0.01)

    # ─────────────────────────────────────────────────────────────────
    # File saving
    # ─────────────────────────────────────────────────────────────────

    def _save_dashboard(self, current_epoch: int):
        """Generate and save a full-resolution 7-panel dashboard to disk."""
        fig = plt.figure(figsize=self.figsize_save, dpi=self.dpi)
        gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.32)

        # Panel 1: Loss
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(self.epochs, self.train_loss_total, "o-",
                 color=self.style_colors["train"], ms=3, lw=1.2, label="Train total")
        ax1.plot(self.epochs, self.val_loss_total, "s-",
                 color=self.style_colors["val"], ms=3, lw=1.2, label="Val total")
        ax1.plot(self.epochs, self.train_loss_final, "o--",
                 color=self.style_colors["train"], ms=2, lw=0.8, alpha=0.5,
                 label="Train final")
        ax1.plot(self.epochs, self.val_loss_final, "s--",
                 color=self.style_colors["val"], ms=2, lw=0.8, alpha=0.5,
                 label="Val final")
        ax1.axvline(x=self.best_epoch, color="red", ls=":", lw=1,
                    label=f"Best (epoch {self.best_epoch})")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
        ax1.set_title("Loss Curves", fontweight="bold")
        ax1.legend(fontsize=7, ncol=3); ax1.grid(True, alpha=0.3)

        # Panel 2: SRCC & LCC
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.plot(self.epochs, self.val_srcc_final, "o-",
                 color=self.style_colors["srcc"], ms=4, lw=1.5, label="SRCC (final)")
        ax2.plot(self.epochs, self.val_lcc_final, "s-",
                 color=self.style_colors["lcc"], ms=4, lw=1.5, label="LCC (final)")
        ax2.plot(self.epochs, self.val_srcc_attr_avg, "o--",
                 color=self.style_colors["srcc"], ms=3, lw=1.0, alpha=0.5,
                 label="SRCC (attr avg)")
        ax2.plot(self.epochs, self.val_lcc_attr_avg, "s--",
                 color=self.style_colors["lcc"], ms=3, lw=1.0, alpha=0.5,
                 label="LCC (attr avg)")
        ax2.axvline(x=self.best_epoch, color="red", ls=":", lw=1)
        best_ep = self.best_epoch
        best_s = self.val_srcc_final[best_ep - 1]
        ax2.annotate(f"Best SRCC: {best_s:.4f}\n(Epoch {best_ep})",
                     xy=(best_ep, best_s),
                     xytext=(best_ep + 0.5, best_s + 0.02),
                     fontsize=8, color="red",
                     arrowprops=dict(arrowstyle="->", color="red", lw=0.8))
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Correlation")
        ax2.set_title("SRCC / LCC", fontweight="bold")
        ax2.legend(fontsize=7, ncol=2); ax2.grid(True, alpha=0.3)

        # Panel 3: LR
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(self.epochs, self.lr_history, "D-",
                 color=self.style_colors["lr"], ms=3, lw=1.2)
        ax3.set_xlabel("Epoch"); ax3.set_ylabel("LR")
        ax3.set_title("Learning Rate", fontweight="bold")
        ax3.set_yscale("log"); ax3.grid(True, alpha=0.3)
        ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))

        # Panel 4: Ortho loss
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(self.epochs, self.train_loss_ortho, "o-",
                 color=self.style_colors["ortho"], ms=3, lw=1.2)
        ax4.set_xlabel("Epoch"); ax4.set_ylabel("Ortho Loss")
        ax4.set_title("Orthogonal Decoupling Loss", fontweight="bold")
        ax4.grid(True, alpha=0.3)

        # Panel 5: Fusion weights
        ax5 = fig.add_subplot(gs[1, 2:])
        cmap20 = plt.get_cmap("tab20")
        for i, name in enumerate(ALL_ATTRS):
            ax5.plot(self.epochs, self.fusion_weights_history[name],
                     "o-", color=cmap20(i / max(NUM_ATTRS - 1, 1)),
                     ms=2, lw=1.0, label=name, alpha=0.85)
        ax5.set_xlabel("Epoch"); ax5.set_ylabel("Contribution")
        ax5.set_title("Fusion Weight Contributions", fontweight="bold")
        ax5.legend(fontsize=6, ncol=3, loc="upper left")
        ax5.grid(True, alpha=0.3)

        # Panel 6: Per-attribute SRCC heatmap
        ax6 = fig.add_subplot(gs[2, :2])
        attr_srcc_matrix = np.array(
            [self.attr_srcc_history[n] for n in ALL_ATTRS])
        im = ax6.imshow(attr_srcc_matrix, aspect="auto", cmap="RdYlGn",
                        vmin=-0.3, vmax=0.6)
        ax6.set_yticks(range(NUM_ATTRS))
        ax6.set_yticklabels(ALL_ATTRS, fontsize=7)
        ax6.set_xticks(range(len(self.epochs)))
        ax6.set_xticklabels([str(e) for e in self.epochs], fontsize=6, rotation=45)
        ax6.set_title("Per-Attribute SRCC Heatmap", fontweight="bold")
        plt.colorbar(im, ax=ax6, shrink=0.8).set_label("SRCC", fontsize=8)

        # Panel 7: Uncertainty log-variances
        ax7 = fig.add_subplot(gs[2, 2:])
        lv_arr = np.array(self.log_var_attrs_history)
        for i, name in enumerate(ALL_ATTRS):
            ax7.plot(self.epochs, lv_arr[:, i], "o-",
                     color=cmap20(i / max(NUM_ATTRS - 1, 1)),
                     ms=2, lw=0.8, label=name, alpha=0.75)
        ax7.plot(self.epochs, self.log_var_final_history, "k-",
                 lw=2, label="final score", alpha=0.9)
        ax7.set_xlabel("Epoch"); ax7.set_ylabel("log σ²")
        ax7.set_title("Uncertainty log-Variances", fontweight="bold")
        ax7.legend(fontsize=5, ncol=2, loc="upper left")
        ax7.grid(True, alpha=0.3)

        fig.suptitle(
            f"Ada-DEGA Training Dashboard — Epoch {current_epoch}",
            fontsize=14, fontweight="bold", y=0.99,
        )
        plt.savefig(
            os.path.join(self.save_dir, f"dashboard_epoch_{current_epoch:04d}.png"),
            bbox_inches="tight", dpi=self.dpi,
        )
        plt.close(fig)  # close file-save figure, not the live one

    # ─────────────────────────────────────────────────────────────────
    # Final summary
    # ─────────────────────────────────────────────────────────────────

    def show_final_summary(self, model: Optional[AdaDEGA] = None):
        """Generate comprehensive final summary dashboard and save to disk."""
        fig = plt.figure(figsize=(20, 14), dpi=self.dpi)
        gs = GridSpec(3, 4, figure=fig, hspace=0.40, wspace=0.35)
        cmap20 = plt.get_cmap("tab20")

        # --- Row 1, Col 1-2: Loss + SRCC dual-axis ---
        ax1 = fig.add_subplot(gs[0, :2])
        ax1b = ax1.twinx()
        l1 = ax1.plot(self.epochs, self.train_loss_total, "o-",
                      color=self.style_colors["train"], ms=3, lw=1.2,
                      label="Train loss")
        l2 = ax1.plot(self.epochs, self.val_loss_total, "s-",
                      color=self.style_colors["val"], ms=3, lw=1.2,
                      label="Val loss")
        l3 = ax1b.plot(self.epochs, self.val_srcc_final, "D-",
                       color=self.style_colors["srcc"], ms=4, lw=1.5,
                       label="Val SRCC (final)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss", color=self.style_colors["train"])
        ax1b.set_ylabel("SRCC", color=self.style_colors["srcc"])
        ax1.tick_params(axis="y", labelcolor=self.style_colors["train"])
        ax1b.tick_params(axis="y", labelcolor=self.style_colors["srcc"])
        lines = l1 + l2 + l3
        ax1.legend(lines, [ln.get_label() for ln in lines], fontsize=7,
                   loc="upper right")
        ax1.set_title("Training Trajectory: Loss & SRCC", fontweight="bold")
        ax1.grid(True, alpha=0.3)

        # --- Row 1, Col 3-4: Final fusion weights bar ---
        ax2 = fig.add_subplot(gs[0, 2:])
        final_weights = [self.fusion_weights_history[n][-1] for n in ALL_ATTRS]
        colors_w = ["#5DADE2" if n in LOW_LEVEL_ATTRS else "#F5B041"
                     for n in ALL_ATTRS]
        bars = ax2.barh(ALL_ATTRS[::-1], final_weights[::-1],
                        color=colors_w[::-1], edgecolor="white")
        for bar, val in zip(bars, final_weights[::-1]):
            ax2.text(bar.get_width() + 0.002,
                     bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=8)
        ax2.set_xlabel("Contribution")
        ax2.set_title("Final Fusion Weight Contributions", fontweight="bold")
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#5DADE2", label="Low-level (color/texture/lighting)"),
            Patch(facecolor="#F5B041", label="High-level (composition/content)"),
        ]
        ax2.legend(handles=legend_elements, fontsize=7, loc="lower right")

        # --- Row 2, Col 1-2: Per-attribute final SRCC ---
        ax3 = fig.add_subplot(gs[1, :2])
        final_attr_srcc = [self.attr_srcc_history[n][-1] for n in ALL_ATTRS]
        colors_a = ["#5DADE2" if n in LOW_LEVEL_ATTRS else "#F5B041"
                     for n in ALL_ATTRS]
        x = np.arange(NUM_ATTRS)
        bars = ax3.bar(x, final_attr_srcc, color=colors_a, edgecolor="white")
        ax3.axhline(y=0, color="gray", lw=0.5)
        for bar, val in zip(bars, final_attr_srcc):
            y_pos = bar.get_height() + 0.01 if val >= 0 else bar.get_height() - 0.04
            ax3.text(bar.get_x() + bar.get_width() / 2, y_pos,
                     f"{val:.3f}", ha="center", fontsize=7, rotation=90)
        ax3.set_xticks(x)
        ax3.set_xticklabels(ALL_ATTRS, fontsize=7, rotation=45, ha="right")
        ax3.set_ylabel("SRCC")
        ax3.set_title("Final Per-Attribute SRCC", fontweight="bold")
        ax3.grid(True, alpha=0.3, axis="y")

        # --- Row 2, Col 3-4: Per-attribute SRCC trajectories ---
        ax4 = fig.add_subplot(gs[1, 2:])
        for i, name in enumerate(ALL_ATTRS):
            ax4.plot(self.epochs, self.attr_srcc_history[name],
                     color=cmap20(i / max(NUM_ATTRS - 1, 1)),
                     lw=1.0, label=name, alpha=0.8)
        ax4.axhline(y=0, color="gray", lw=0.5, ls="--")
        ax4.set_xlabel("Epoch"); ax4.set_ylabel("SRCC")
        ax4.set_title("Per-Attribute SRCC Trajectories", fontweight="bold")
        ax4.legend(fontsize=5, ncol=2, loc="lower left")
        ax4.grid(True, alpha=0.3)

        # --- Row 3, Col 1-2: Summary table ---
        ax5 = fig.add_subplot(gs[2, :2])
        ax5.axis("off")
        table_data = [
            ["Epoch", f"{self.epochs[-1]}  (best={self.best_epoch})", "", ""],
            ["Best SRCC (final)", f"{self.best_srcc:.4f}", "", ""],
            ["Val LCC (final)", f"{self.val_lcc_final[-1]:.4f}", "", ""],
            ["Val SRCC (attr avg)", f"{self.val_srcc_attr_avg[-1]:.4f}", "", ""],
            ["Final ortho loss", f"{self.train_loss_ortho[-1]:.4f}", "", ""],
            ["", "", "", ""],
            ["Attribute", "Weight", "SRCC", "Type"],
        ]
        for name in ALL_ATTRS:
            a_type = "Low" if name in LOW_LEVEL_ATTRS else "High"
            table_data.append([
                name,
                f"{self.fusion_weights_history[name][-1]:.4f}",
                f"{self.attr_srcc_history[name][-1]:.4f}",
                a_type,
            ])
        table = ax5.table(
            cellText=table_data, cellLoc="center", loc="center",
            colWidths=[0.30, 0.20, 0.20, 0.15],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#E8F8F5")
            elif row == 6:
                cell.set_facecolor("#FDEBD0")
        ax5.set_title("Training Summary & Final Fusion Weights", fontweight="bold")

        # --- Row 3, Col 3-4: Text summary ---
        ax6 = fig.add_subplot(gs[2, 2:])
        ax6.axis("off")
        best_idx = self.best_epoch - 1
        sorted_attrs = sorted(
            ALL_ATTRS,
            key=lambda n: self.fusion_weights_history[n][-1], reverse=True,
        )
        low_sum = sum(self.fusion_weights_history[n][-1] for n in LOW_LEVEL_ATTRS)
        high_sum = sum(self.fusion_weights_history[n][-1] for n in HIGH_LEVEL_ATTRS)
        summary_lines = [
            "=" * 44,
            "   Ada-DEGA Training - Final Summary",
            "=" * 44,
            "",
            f"  Total epochs:  {self.epochs[-1]}",
            f"  Best epoch:    {self.best_epoch}",
            "",
            f"  Best SRCC (final):    {self.best_srcc:.4f}",
            f"  Best LCC (final):     {self.val_lcc_final[best_idx]:.4f}",
            f"  Best SRCC (attr avg): {self.val_srcc_attr_avg[best_idx]:.4f}",
            f"  Best MSE:             {self.val_mse_final[best_idx]:.4f}",
            "",
            f"  LR range:  {self.lr_history[0]:.2e} -> {self.lr_history[-1]:.2e}",
            f"  Ortho loss (final): {self.train_loss_ortho[-1]:.4f}",
            "",
            "  Top-3 attributes by contribution:",
        ]
        for i, name in enumerate(sorted_attrs[:3]):
            w = self.fusion_weights_history[name][-1]
            summary_lines.append(f"    {i + 1}. {name}: {w:.4f}")
        summary_lines += [
            "",
            f"  Low-level total:  {low_sum:.4f} (5 attrs)",
            f"  High-level total: {high_sum:.4f} (6 attrs)",
            "",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ]
        ax6.text(0.05, 0.95, "\n".join(summary_lines),
                 transform=ax6.transAxes, fontsize=9,
                 verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="#F8F9F9", alpha=0.8))

        fig.suptitle(
            "Ada-DEGA Training — Final Summary Dashboard",
            fontsize=16, fontweight="bold", y=1.01,
        )
        final_path = os.path.join(self.save_dir, "FINAL_SUMMARY.png")
        plt.savefig(final_path, bbox_inches="tight", dpi=self.dpi)
        plt.close(fig)
        print(f"\nFinal summary saved to: {final_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Full training loop
# ═══════════════════════════════════════════════════════════════════════════


def train(
    model: AdaDEGA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    ortho_weight: float = 0.05,
    warmup_epochs: int = 10,
    step_epochs: int = 30,
    decay: float = 0.1,
    patience: int = 15,
    use_amp: bool = True,
    use_multi_gpu: bool = True,
    use_compile: bool = False,
    grad_accum_steps: int = 1,
    device: Optional[torch.device] = None,
    save_path: Optional[str] = None,
    visualizer: Optional[TrainingVisualizer] = None,
    mixup_alpha: float = 0.2,
    max_grad_norm: float = 1.0,
    use_ema: bool = True,
    ema_decay: float = 0.999,
    test_loader: Optional[DataLoader] = None,
    # Fix 2: contrastive + ranking loss weights
    contrast_weight: float = 0.0,
    rank_weight: float = 0.0,
    entropy_weight: float = 0.0,
    # Fix 4: external scheduler + SWA
    ext_scheduler: Optional[object] = None,
    ext_optimizer: Optional[torch.optim.Optimizer] = None,
    swa: Optional[object] = None,
    # Ortho warmup: gradually increase ortho_weight from 0 to target
    ortho_warmup_epochs: int = 15,
    ortho_target: float = 0.05,
    # Rank warmup: gradually increase rank_weight to avoid early explosion
    rank_warmup_epochs: int = 15,
    rank_target: float = 0.02,
    # Plot directory
    plot_dir: Optional[str] = None,
) -> AdaDEGA:
    """
    完整训练循环。

    Args:
        model: AdaDEGA 模型实例
        train_loader: 训练数据 DataLoader
        val_loader: 验证数据 DataLoader
        epochs: 训练轮数
        lr: 初始学习率
        weight_decay: AdamW 权重衰减
        ortho_weight: 正交解耦损失权重
        warmup_epochs: 线性预热轮数
        step_epochs: 学习率衰减间隔
        decay: 学习率衰减因子
        patience: 早停耐心值
        use_amp: 是否使用自动混合精度 (仅 GPU)
        use_multi_gpu: 是否使用多 GPU DataParallel
        use_compile: 是否使用 torch.compile (PyTorch 2.0+, 仅 GPU)
        grad_accum_steps: 梯度累积步数 (增大等效 batch_size)
        device: 指定设备 (None=自动选择最佳)
        save_path: 最佳模型保存路径 (None=不保存)
        visualizer: TrainingVisualizer 实例 (None=不启用可视化)
        mixup_alpha: MixUp beta 分布参数 (0=禁用)
        max_grad_norm: 梯度裁剪最大范数
        use_ema: 是否使用 EMA 权重平均
        ema_decay: EMA 衰减率
        test_loader: 测试集 DataLoader (用于最终评估)

    Returns:
        训练好的模型 (已加载最佳权重)
    """
    # ---- GPU 环境配置 ----
    device = setup_gpu(device)

    # ---- 模型包装 (多GPU + compile) ----
    model = wrap_model(model, device, use_multi_gpu=use_multi_gpu, use_compile=use_compile)

    # ---- 优化器 & 调度器 & EMA ----
    criterion = AdaDEGALoss(
        ortho_weight=ortho_weight,
        contrast_weight=contrast_weight,
        rank_weight=rank_weight,
        entropy_weight=entropy_weight,
    )
    optimizer = ext_optimizer if ext_optimizer is not None else \
        torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if ext_scheduler is not None:
        scheduler = ext_scheduler
    else:
        scheduler = WarmupScheduler(optimizer, warmup_epochs, lr, step_epochs, decay)
    scaler = torch.amp.GradScaler("cuda") if use_amp and device.type == "cuda" else None
    ema = EMAModel(model, decay=ema_decay) if use_ema else None

    # ---- 自动创建可视化器 ----
    if plot_dir and visualizer is None:
        visualizer = TrainingVisualizer(save_dir=plot_dir)
        print(f"Visualizer created: saving plots to {plot_dir}")

    # ---- 训练配置日志 ----
    effective_bs = train_loader.batch_size * grad_accum_steps
    if device.type == "cuda":
        effective_bs *= torch.cuda.device_count() if use_multi_gpu else 1

    print(f"训练配置:")
    print(f"  设备: {device}")
    print(f"  Batch size: {train_loader.batch_size} x {grad_accum_steps} 累积"
          f" = 等效 {effective_bs}")
    print(f"  AMP: {'启用' if scaler is not None else '禁用'}")
    print(f"  ortho_weight: {ortho_weight}")
    print(f"  lr: {lr}, warmup: {warmup_epochs} epochs")
    print(f"  patience: {patience}, epochs: {epochs}")
    if save_path:
        print(f"  模型保存路径: {save_path}")
    print()

    best_val_srcc = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        # ---- Ortho warmup: gradually increase ortho weight ----
        if ortho_warmup_epochs > 0 and epoch <= ortho_warmup_epochs:
            frac = epoch / ortho_warmup_epochs
            criterion.ortho_weight = ortho_target * frac
        else:
            criterion.ortho_weight = ortho_target

        # ---- Rank warmup: prevent early explosion from unbounded pairwise loss ----
        if rank_warmup_epochs > 0 and epoch <= rank_warmup_epochs:
            frac = epoch / rank_warmup_epochs
            criterion.rank_weight = rank_target * frac
        else:
            criterion.rank_weight = rank_target

        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            grad_accum_steps=grad_accum_steps,
            mixup_alpha=mixup_alpha,
            max_grad_norm=max_grad_norm,
            ema=ema,
        )
        val_metrics = validate(model, val_loader, criterion, device)
        current_lr = scheduler.step()

        # ---- SWA: update after each epoch ----
        if swa is not None:
            swa.step(epoch)

        # GPU 内存清理 (每隔几轮)
        if device.type == "cuda" and epoch % 5 == 0:
            torch.cuda.empty_cache()

        # 主日志行
        print(
            f"Epoch {epoch:3d}/{epochs} | lr={current_lr:.2e} | "
            f"train_loss={train_metrics['total']:.4f} | "
            f"val_loss={val_metrics['total']:.4f} | "
            f"val_SRCC_final={val_metrics['SRCC_final']:.4f} | "
            f"val_LCC_final={val_metrics['LCC_final']:.4f} | "
            f"val_SRCC_attr_avg={val_metrics['SRCC_attr_avg']:.4f}"
        )
        if 'branch_cos_sim' in val_metrics:
            print(f"         branch_cos_sim={val_metrics['branch_cos_sim']:.4f} "
                  f"(target <0.10 for decoupled)")
                # 属性损失 (精简，用易读缩写)
        _ATTR_ABBR = {
            "color_harmony": "Harmony", "vivid_color": "V.Color",
            "good_lighting": "Light", "motion_blur": "M.Blur",
            "shallow_depth_of_field": "DoF", "rule_of_thirds": "Thirds",
            "balancing_element": "Balance", "repetition": "Repeat",
            "symmetry": "Symm", "interesting_content": "Content",
            "object_emphasis": "Emphasis",
        }
        attr_loss_str = " | ".join(
            f"{_ATTR_ABBR.get(name, name)}:{train_metrics[f'attr_{name}']:.3f}"
            for name in ALL_ATTRS
        )
        print(f"         ortho={train_metrics['ortho']:.4f} | {attr_loss_str}")

        # 更新可视化器
        if visualizer is not None:
            visualizer.update(epoch, train_metrics, val_metrics, current_lr, model)

        if val_metrics["SRCC_final"] > best_val_srcc:
            best_val_srcc = val_metrics["SRCC_final"]
            best_epoch = epoch
            underlying = model.module if isinstance(model, nn.DataParallel) else model
            # Save EMA weights if available, else raw weights
            if ema is not None:
                # 先备份训练权重 → 应用 EMA → 保存 → 恢复训练权重
                backup = {n: p.data.clone() for n, p in underlying.named_parameters()
                         if p.requires_grad}
                ema.apply_shadow()
                best_state = {k: v.cpu().clone() for k, v in underlying.state_dict().items()}
                ema.restore(backup)
            else:
                best_state = {k: v.cpu().clone() for k, v in underlying.state_dict().items()}
            no_improve = 0

            if save_path:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "best_srcc": best_val_srcc,
                    "optimizer_state_dict": optimizer.state_dict(),
                }, save_path)
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best was epoch {best_epoch})")
            break

    # 恢复最佳权重（或使用SWA）
    underlying = model.module if isinstance(model, nn.DataParallel) else model
    if swa is not None and swa.enabled:
        swa.apply()
        print(f"SWA weights applied from epoch {swa.start_epoch}")
    elif best_state is not None:
        underlying.load_state_dict(best_state)
    print(f"Best val SRCC (final): {best_val_srcc:.4f} (epoch {best_epoch})")

    # 测试集评估（检测过拟合）
    if test_loader is not None:
        test_metrics = validate(model, test_loader, criterion, device)
        gap = best_val_srcc - test_metrics["SRCC_final"]
        print(f"Test  SRCC (final): {test_metrics['SRCC_final']:.4f}")
        print(f"Val-Test SRCC gap:   {gap:+.4f} {'(overfitting!)' if gap > 0.05 else '(OK)'}")

    # 生成最终可视化总结
    if visualizer is not None:
        underlying = model.module if isinstance(model, nn.DataParallel) else model
        visualizer.show_final_summary(underlying)

    return model


# ═══════════════════════════════════════════════════════════════════════════
# Sanity check / demo
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    # --- GPU 环境检测 ---
    print("=" * 60)
    print("  GPU 环境检测")
    print("=" * 60)
    device = setup_gpu()

    # --- Model sanity ---
    print(f"\n=== 模型健全性检查 ===")
    model = AdaDEGA()
    model.train()
    dummy_input = torch.randn(2, 3, 224, 224)
    outputs = model(dummy_input, return_details=True)

    print("=== Output keys ===")
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}")
        else:
            print(f"  {k}: {v}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    # Verify 11 attribute branches
    print(f"\nAttribute branches: {NUM_ATTRS}")
    print(f"  Low-level ({len(LOW_LEVEL_ATTRS)}): {LOW_LEVEL_ATTRS}")
    print(f"  High-level ({len(HIGH_LEVEL_ATTRS)}): {HIGH_LEVEL_ATTRS}")

    # Test loss with 12-dim targets (11 attrs + overall)
    criterion = AdaDEGALoss(ortho_weight=0.01)
    dummy_targets = torch.rand(2, 12)
    total_loss, loss_dict = criterion(outputs, dummy_targets, model)
    print(f"\nLoss with 12-dim targets: total={total_loss.item():.4f}")
    print(f"  final={loss_dict['final'].item():.4f}, ortho={loss_dict['ortho'].item():.4f}")
    attr_avg = sum(loss_dict[f"attr_{n}"].item() for n in ALL_ATTRS) / NUM_ATTRS
    print(f"  attr avg loss: {attr_avg:.4f}")

    # Test backward pass
    total_loss.backward()
    print("Backward pass: OK")

    # --- GPU 传输测试 ---
    if device.type == "cuda":
        print(f"\n=== GPU 传输测试 ===")
        model_gpu = wrap_model(AdaDEGA(), device, use_multi_gpu=False, use_compile=False)
        x_gpu = torch.randn(4, 3, 224, 224).to(device)
        t_gpu = torch.rand(4, 12).to(device)
        with torch.amp.autocast("cuda", enabled=True):
            out_gpu = model_gpu(x_gpu, return_details=True)
        print(f"  GPU forward: OK")
        print(f"  GPU memory allocated: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"  GPU memory reserved:  {torch.cuda.memory_reserved()/1024**2:.1f} MB")
        torch.cuda.empty_cache()

    # --- Dataset test ---
    print(f"\n=== AADB Dataset test ===")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str,
                        default=r"C:\Users\14397\Downloads\Compressed\AADB\AADB",
                        help="Path to AADB data directory (with AADBinfo.mat)")
    parser.add_argument("--gpu", action="store_true", default=False,
                        help="Force GPU training test")
    args, _ = parser.parse_known_args()

    if args.data_dir and os.path.isdir(args.data_dir):
        try:
            train_loader, val_loader, test_loader = create_aadb_dataloaders(
                args.data_dir, batch_size=16
            )
            batch_img, batch_targets = next(iter(train_loader))
            print(f"Batch image shape:  {batch_img.shape}")
            print(f"Batch targets shape: {batch_targets.shape}  (11 attrs + overall)")
            print(f"Target range:       [{batch_targets.min():.3f}, {batch_targets.max():.3f}]")
            print(f"Target mean/std:    {batch_targets.mean():.3f} / {batch_targets.std():.3f}")

            # Quick forward pass with real data (on best device)
            model = model.to(device)
            batch_img = batch_img.to(device)
            batch_targets = batch_targets.to(device)
            with torch.no_grad():
                out = model(batch_img)
                final = out['final_score'].cpu().numpy()
                truth = batch_targets[:, NUM_ATTRS].cpu().numpy()
                print(f"\nModel output vs target (first 8 samples):")
                print(f"  final_score: {np.array2string(final[:8], precision=3)}")
                print(f"  truth:       {np.array2string(truth[:8], precision=3)}")
                print(f"\nFusion weights (learnable, pre-training):")
                for name in ALL_ATTRS:
                    w = out[f"{name}_contribution"].item()
                    print(f"  {name}: {w:.3f}")

            # Quick training step test (on best device)
            print(f"\n--- Training step test ({device}) ---")
            model.train()
            criterion = AdaDEGALoss(ortho_weight=0.01)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
            optimizer.zero_grad()
            use_amp = scaler is not None
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(batch_img, return_details=True)
                loss, loss_dict = criterion(outputs, batch_targets, model)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            print(f"Loss: {loss.item():.4f}")
            print(f"  final={loss_dict['final'].item():.4f}, ortho={loss_dict['ortho'].item():.4f}")
            print(f"  attr avg loss: {sum(loss_dict[f'attr_{n}'].item() for n in ALL_ATTRS)/NUM_ATTRS:.4f}")
            print("Training step: OK")
        except Exception as e:
            import traceback
            print(f"Dataset test failed: {e}")
            traceback.print_exc()
    else:
        print(f"Data directory not found: {args.data_dir}")
        print("Download AADB from https://ics.uci.edu/~skong2/aesthetics.html")
