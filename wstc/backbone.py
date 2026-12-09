"""The existing UniShape compatibility adapter, with package-local paths.

The two upstream source files are copied unchanged into vendor/UniShape/models.
Runtime substitutions match the research adapter; the additional squeeze(-1)
substitution supports batch size one without changing batches of size > 1.
"""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

ROOT = Path(__file__).resolve().parents[1]


def execute(path, replacements=(), namespace=None):
    source = path.read_text(encoding="utf-8")
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"Expected pinned source fragment missing: {path.name}")
        source = source.replace(old, new)
    ns = {"__name__": "idmt_portable_author_code"}
    if namespace:
        ns.update(namespace)
    exec(compile(source, str(path), "exec"), ns)
    return ns


class AutoModule(nn.Module):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        original = cls.__dict__.get("__init__")
        if original:
            def init(self, *args, **kw):
                nn.Module.__init__(self)
                original(self, *args, **kw)
            cls.__init__ = init


def init_linear(module, nonlin=None, init="auto", bias_std=.01):
    if getattr(module, "bias", None) is not None:
        nn.init.normal_(module.bias, 0, bias_std)
    nn.init.kaiming_normal_(module.weight)


def sdpa_forward(self, x):
    q, k, v = [
        rearrange(t, "b n (h d) -> b h n d", h=self.heads)
        for t in self.to_qkv(x).chunk(3, -1)
    ]
    z = F.scaled_dot_product_attention(
        q, k, v, dropout_p=self.dropout.p if self.training else 0.
    )
    return self.to_out(rearrange(z, "b h n d -> b n (h d)"))


def unishape(pretrained=False):
    root = ROOT / "vendor" / "UniShape"
    net = execute(root / "models" / "networks.py", [
        ("from fastai.basics import *", ""),
        ("torch.randn(hidden_dim).cuda()", "torch.randn(hidden_dim)"),
    ], {"Module": AutoModule, "init_linear": init_linear, "noop": lambda x: x})
    net["Attention"].forward = sdpa_forward
    ns = execute(root / "models" / "unishapemodel_finetune.py", [
        ("from timm.models.layers import trunc_normal_", "from torch.nn.init import trunc_normal_"),
        ("from .networks import TokenGeneratorUnit, TransformerEnc, InceptionModule", ""),
        ("        features = self.fc_token_shape(trans_enc_class_token)",
         "        if labels is None:\n            return cls_results\n\n        features = self.fc_token_shape(trans_enc_class_token)"),
        ("self.attention_head(shape_tokens).squeeze()", "self.attention_head(shape_tokens).squeeze(-1)"),
    ], {k: net[k] for k in ["TokenGeneratorUnit", "TransformerEnc", "InceptionModule"]})
    core = ns["UniShapeModel"](
        SimpleNamespace(), series_size=2048, in_channels=128,
        window_emb_dim=128, out_channels=2, shape_ratio=.6,
        scale_len=5, shape_alpha=.01,
    )
    info = {"pretrained": pretrained, "scale_len": 5, "shape_ratio": .6,
            "shape_alpha": .01, "eval_labels": False, "sdpa": True, "ensemble": 1}
    if pretrained:
        state = torch.load(
            ROOT / "pretrained" / "unishape_checkpoint_finetune.pth",
            map_location="cpu", weights_only=True,
        )["state_dict"]
        current = core.state_dict()
        matched = {}
        for k, v in state.items():
            if k.startswith("backbone.") and not k.startswith("backbone.fc."):
                k = k[len("backbone."):]
            elif k.startswith("backbone.") or k.startswith("fc."):
                continue
            if k == "transformer_enc.pos_encoder.pe":
                continue
            if k in current and v.shape == current[k].shape:
                matched[k] = v
        msg = core.load_state_dict(matched, strict=False)
        info.update(loaded_keys=len(matched), missing_keys=msg.missing_keys,
                    loaded_values=sum(v.numel() for v in matched.values()))
    core.provenance = info
    return core
