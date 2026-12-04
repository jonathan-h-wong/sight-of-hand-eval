"""Patch a HOISDF checkout (amathislab/HOISDF@666e5b7) for current torchvision: resnet.model_urls was removed in
torchvision 0.13; HOISDF only uses it for the ImageNet init when training. The same URLs are defined inline.
Usage: python3 patch_src.py HOISDF_DIR
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "common/nets/resnet.py"
s = p.read_text()
old = "from torchvision.models.resnet import BasicBlock, Bottleneck, model_urls"
urls = {18: "resnet18-5c106cde.pth", 34: "resnet34-333f7ec4.pth", 50: "resnet50-19c8e357.pth",
        101: "resnet101-5d3b4d8f.pth", 152: "resnet152-b121ed2d.pth"}
new = ("from torchvision.models.resnet import BasicBlock, Bottleneck\n"
       "model_urls = " + repr({f"resnet{d}": f"https://download.pytorch.org/models/{u}" for d, u in urls.items()}))
if old in s:
    p.write_text(s.replace(old, new))
    print("patched", p)
else:
    assert "model_urls = {" in s, "unexpected resnet.py"
