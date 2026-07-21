"""
LocalGlobalFusionNet and its building blocks -- ported verbatim (architecture-wise)
from `Fusion/build_fusion_notebooks.py`. Forward-pass math, layer names, and
dimensions match exactly, so a checkpoint trained by one of the 32 notebooks loads
straight into this class with `load_state_dict`.

Supports every (cnn_backbone, transformer) combination the notebooks can produce --
not just the two current finalists -- since the whole point of the model registry
(config.py) is that adding another trained config later should need zero code changes
here.
"""
import torch
import torch.nn as nn
from torchvision import models

try:
    import timm
except ImportError:  # only needed if a ViT-S/16 config is actually selected
    timm = None


class ProjectionHead(nn.Module):
    """Maps a backbone feature vector into the shared fusion space."""
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(x)


class AdaptiveFusion(nn.Module):
    """Learns a per-feature gate alpha and blends local + global features."""
    def __init__(self, feature_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, f_local, f_global):
        concat_feat = torch.cat([f_local, f_global], dim=1)
        alpha = self.gate(concat_feat)
        fused = alpha * f_local + (1.0 - alpha) * f_global
        return fused, alpha


def _build_cnn_branch(cnn_backbone: str, pretrained: bool):
    """Returns (cnn_features, cnn_pool, cnn_out_dim, gradcam_target_getter)."""
    if cnn_backbone == "EfficientNet-B4" or cnn_backbone == "EN-B4":
        cnn = models.efficientnet_b4(
            weights=models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        )
        cnn_features = cnn.features
        cnn_pool = nn.AdaptiveAvgPool2d(1)
        cnn_out_dim = cnn.classifier[1].in_features
        gradcam_target = lambda m: m.cnn_features[-1]

    elif cnn_backbone == "ResNet-50" or cnn_backbone == "ResNet50":
        cnn = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        cnn_features = nn.Sequential(*list(cnn.children())[:-2])
        cnn_pool = nn.AdaptiveAvgPool2d(1)
        cnn_out_dim = cnn.fc.in_features
        gradcam_target = lambda m: m.cnn_features[-1]

    elif cnn_backbone == "DenseNet-121" or cnn_backbone == "DenseNet121":
        cnn = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT if pretrained else None
        )
        cnn_features = cnn.features
        cnn_pool = nn.Sequential(nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1))
        cnn_out_dim = cnn.classifier.in_features
        gradcam_target = lambda m: m.cnn_features.denseblock4

    elif cnn_backbone == "ConvNeXt-Tiny":
        cnn = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        )
        cnn_features = cnn.features
        cnn_pool = nn.AdaptiveAvgPool2d(1)
        cnn_out_dim = cnn.classifier[2].in_features
        gradcam_target = lambda m: m.cnn_features[-1]

    else:
        raise ValueError(f"Unknown cnn_backbone: {cnn_backbone!r}")

    return cnn_features, cnn_pool, cnn_out_dim, gradcam_target


def _build_transformer_branch(transformer: str, pretrained: bool):
    """Returns (transformer_module, global_out_dim)."""
    if transformer == "ViT-S/16" or transformer == "ViTS16":
        if timm is None:
            raise ImportError("timm is required for the ViT-S/16 transformer branch (pip install timm)")
        transformer_module = timm.create_model(
            "vit_small_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,
        )
        global_out_dim = transformer_module.num_features

    elif transformer == "Swin-T" or transformer == "SwinT":
        swin = models.swin_t(weights=models.Swin_T_Weights.DEFAULT if pretrained else None)
        global_out_dim = swin.head.in_features
        swin.head = nn.Identity()
        transformer_module = swin

    else:
        raise ValueError(f"Unknown transformer: {transformer!r}")

    return transformer_module, global_out_dim


class LocalGlobalFusionNet(nn.Module):
    """CNN (local) + transformer (global) with adaptive gated fusion.

    Same architecture as every Fusion/*.ipynb notebook -- see build_fusion_notebooks.py
    for the generator this was ported from.
    """
    def __init__(self, num_classes, cnn_backbone, transformer, proj_dim=512,
                 dropout=0.3, pretrained=True):
        super().__init__()

        # ---- CNN branch (LOCAL) ----
        self.cnn_features, self.cnn_pool, cnn_out_dim, self._gradcam_target = \
            _build_cnn_branch(cnn_backbone, pretrained)

        # ---- Transformer branch (GLOBAL) ----
        self.transformer, global_out_dim = _build_transformer_branch(transformer, pretrained)

        # ---- Project both branches into a shared space ----
        self.local_proj = ProjectionHead(cnn_out_dim, proj_dim, dropout)
        self.global_proj = ProjectionHead(global_out_dim, proj_dim, dropout)

        # ---- Adaptive gated fusion ----
        self.fusion = AdaptiveFusion(proj_dim)

        # ---- Multi-class classifier head ----
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(proj_dim // 2, num_classes),
        )

    def forward(self, x):
        # CNN branch -> local feature vector
        cnn_map = self.cnn_features(x)
        cnn_vec = self.cnn_pool(cnn_map).flatten(1)

        # Transformer branch -> global feature vector
        global_vec = self.transformer(x)

        # project to shared space
        f_local = self.local_proj(cnn_vec)
        f_global = self.global_proj(global_vec)

        # adaptive fusion
        fused, alpha = self.fusion(f_local, f_global)

        # multi-class logits
        logits = self.classifier(fused)
        return logits, fused, alpha

    def gradcam_target_layer(self):
        """The CNN branch's last conv block -- same target used in every notebook's
        Grad-CAM cells."""
        return self._gradcam_target(self)


def build_model_for_registry_entry(model_cfg: dict, num_classes: int = 7) -> LocalGlobalFusionNet:
    """Builds an untrained-shape LocalGlobalFusionNet matching a MODEL_REGISTRY
    entry's cnn_backbone/transformer, ready to have a checkpoint's state_dict loaded
    into it. pretrained=False here -- we're about to overwrite every weight anyway,
    so there's no reason to spend time/bandwidth downloading ImageNet weights."""
    return LocalGlobalFusionNet(
        num_classes=num_classes,
        cnn_backbone=model_cfg["cnn_backbone"],
        transformer=model_cfg["transformer"],
        proj_dim=512,
        dropout=0.3,
        pretrained=False,
    )
