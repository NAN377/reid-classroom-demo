"""Feature extraction for the local classroom demo."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torchvision import models as tv_models
from torchvision import transforms as T

WEIGHT = "resnet50-0676ba61.pth"
SHA = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
preprocess = T.Compose([T.Resize((256, 128)), T.ToTensor(),
                        T.Normalize([.485, .456, .406], [.229, .224, .225])])

# Adapted from lifelong-reid-clip/lreid/models/backbones.py
# Keep the last stride and spatial map, load cached ImageNet V1 explicitly.
class ResNet50ReID(nn.Module):
    def __init__(self):
        super().__init__()
        net = tv_models.resnet50(weights=None)
        file = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT
        if file.exists():
            if hashlib.sha256(file.read_bytes()).hexdigest() != SHA:
                raise ValueError("Unexpected ResNet weight checksum")
            state = torch.load(file, map_location="cpu", weights_only=True)
        else:
            state = tv_models.ResNet50_Weights.IMAGENET1K_V1.get_state_dict(
                progress=True, check_hash=True)
        net.load_state_dict(state)
        for layer in net.layer4.modules():
            if isinstance(layer, nn.Conv2d) and layer.stride == (2, 2):
                layer.stride = (1, 1)
        self.encoder = nn.Sequential(*list(net.children())[:-2])
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        spatial = self.encoder(x)
        features = nn.functional.normalize(self.gap(spatial).flatten(1), dim=1)
        heat = spatial.norm(dim=1).flatten(1)
        heat = heat - heat.amin(dim=1, keepdim=True)
        heat = heat / heat.amax(dim=1, keepdim=True).clamp_min(1e-8)
        return features, (heat * 255).round().byte()


class Encoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = ResNet50ReID().eval().to(self.device)

    @torch.inference_mode()
    def encode(self, images):
        batch = torch.stack([preprocess(im.convert("RGB")) for im in images])
        features, maps = self.model(batch.to(self.device))
        return [dict(vec=[round(v, 7) for v in row], heat=heat)
                for row, heat in zip(features.tolist(), maps.tolist())]
