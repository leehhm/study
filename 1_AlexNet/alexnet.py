"""layers-145 전용 PyTorch 학습·평가 코드. 원본 구현은 original/에 보존했다."""

import argparse
import configparser
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


CONFIG = Path(__file__).resolve().parent / "original" / "layers"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_cfg(filename):
    cfg = configparser.ConfigParser(interpolation=None)
    with (CONFIG / filename).open(encoding="utf-8") as f:
        cfg.read_file(f)
    return cfg


def shared(section, key, cast=float):
    """여러 입력이 한 출력을 만들 때 145 설정은 입력별로 같은 값을 준다."""
    values = [cast(v) for v in section[key].split(",")]
    if len(set(values)) != 1:
        raise ValueError(f"[{section.name}] {key}: 입력마다 다른 값은 지원하지 않습니다.")
    return values[0]


def devices(mode):
    if mode == "auto":
        mode = "cuda" if torch.cuda.is_available() else "cpu"
    if mode == "dual":
        if torch.cuda.device_count() < 2:
            raise ValueError("--device dual에는 CUDA GPU 두 개가 필요합니다.")
        return ("cuda:0", "cuda:1")
    if mode == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다. --device cpu를 선택하세요.")
    return (mode, mode)


class SpatialNorm(nn.Module):
    """rnorm은 한 채널 안에서 주변 화소의 제곱 평균을 사용한다."""

    def __init__(self, size, params):
        super().__init__()
        self.size = size
        self.scale = params.getfloat("scale")
        self.power = params.getfloat("pow")

    def forward(self, x):
        mean_sq = F.avg_pool2d(x.square(), self.size, 1, self.size // 2)
        return x / (1 + self.scale * mean_sq).pow(self.power)


class Keep(nn.Module):
    """원본 hs의 규칙을 따라 학습 시 마스킹하고 평가 시 keep을 곱한다."""

    def __init__(self, keep, enabled):
        super().__init__()
        self.keep, self.enabled = keep, enabled

    def forward(self, x):
        if self.training and self.enabled:
            return x * (torch.rand_like(x) < self.keep)
        return x * self.keep


class AlexNet145(nn.Module):
    """각 CFG 섹션의 inputs 순서와 gpu 번호를 유지해 두 경로를 구성한다."""

    def __init__(self, num_classes=None, device="auto"):
        super().__init__()
        self.cfg = read_cfg("layers-145.cfg")
        self.params = read_cfg("layer-params-145.cfg")
        self.ops = nn.ModuleDict()
        self.parents, self.location = {}, {}
        self.shapes = {"data": (3, 224, 224)}
        gpu = devices(device)
        logical = {"data": 0}

        for name in self.cfg.sections():
            section = self.cfg[name]
            kind = section["type"]
            # CrossEntropyLoss가 log-softmax와 음의 로그우도를 함께 계산한다.
            if kind in {"data", "softmax", "cost.logreg"}:
                continue
            inputs = [s.strip() for s in section["inputs"].split(",")]
            self.parents[name] = inputs
            logical[name] = section.getint("gpu", fallback=logical[inputs[0]])
            self.location[name] = gpu[logical[name]]
            shapes = [self.shapes[src] for src in inputs]
            shape = shapes[0]
            ops = []

            if kind == "conv":
                channels = [int(v) for v in section["channels"].split(",")]
                if channels != [s[0] for s in shapes]:
                    raise ValueError(f"{name}: 입력 채널 수가 CFG와 다릅니다.")
                n = shared(section, "filters", int)
                k = shared(section, "filterSize", int)
                stride = shared(section, "stride", int)
                pad = shared(section, "padding", int)
                # 원본 layer.py는 출력 크기를 올림한다. Conv1은 오른쪽과 아래에 3칸 필요하다.
                length = shape[-1] + 2 * pad - k
                extra = (-length) % stride
                if extra:
                    ops.append(nn.ZeroPad2d((0, extra, 0, extra)))
                weight_layer = nn.Conv2d(sum(channels), n, k, stride, pad)
                side = 1 + math.ceil(length / stride)
                shape = (n, side, side)
            elif kind == "fc":
                n = section.getint("outputs")
                if name == "fc1000" and num_classes is not None:
                    n = num_classes
                weight_layer = nn.Linear(sum(math.prod(s) for s in shapes), n)
                shape = (n,)
            elif kind == "pool":
                k, stride = section.getint("sizeX"), section.getint("stride")
                ops.append(nn.MaxPool2d(k, stride, ceil_mode=True))
                side = 1 + math.ceil((shape[-1] - k) / stride)
                shape = (shape[0], side, side)
            elif kind == "cmrnorm":
                p = self.params[name]
                ops.append(nn.LocalResponseNorm(
                    section.getint("size"), alpha=p.getfloat("scale"),
                    beta=p.getfloat("pow"), k=p.getfloat("minDiv")))
            elif kind == "rnorm":
                ops.append(SpatialNorm(section.getint("size"), self.params[name]))
            elif kind == "hs":
                ops.append(Keep(section.getfloat("keep"), self.params[name].getboolean("enable")))
            else:
                raise ValueError(f"지원하지 않는 레이어 {name} ({kind})")

            if kind in {"conv", "fc"}:
                nn.init.normal_(weight_layer.weight, std=shared(section, "initW"))
                nn.init.constant_(weight_layer.bias, section.getfloat("initB", fallback=0.0))
                ops.append(weight_layer)
            if section.get("neuron") == "relu":
                ops.append(nn.ReLU())
            self.shapes[name] = shape
            self.ops[name] = nn.Sequential(*ops).to(self.location[name])

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.shapes["data"]:
            raise ValueError("입력 모양은 [N, 3, 224, 224]여야 합니다.")
        values = {"data": x}
        for name, op in self.ops.items():
            parts = [values[src].to(self.location[name]) for src in self.parents[name]]
            if self.cfg[name]["type"] == "fc":
                parts = [v.flatten(1) for v in parts]
            # conv3a는 두 입력의 128채널을 합쳐 192채널을 출력한다.
            z = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            values[name] = op(z)
        return values["fc1000"]

    def optimizer(self, lr):
        groups = []
        for name, op in self.ops.items():
            if self.cfg[name]["type"] not in {"conv", "fc"}:
                continue
            p = self.params[name]
            layer = next(m for m in op if isinstance(m, (nn.Conv2d, nn.Linear)))
            # 공개된 epsW/epsB는 학습 후반 값이다. 처음부터 학습할 때는 새 학습률을 쓴다.
            groups.append(dict(params=[layer.weight], lr=lr, momentum=shared(p, "momW"),
                               weight_decay=shared(p, "wc")))
            groups.append(dict(params=[layer.bias], lr=2 * lr, momentum=p.getfloat("momB")))
        return torch.optim.SGD(groups, lr=lr, foreach=False)


class FolderImages(Dataset):
    """상위 폴더 이름이 정답 클래스다. 테스트에도 학습 시의 번호를 사용한다."""

    def __init__(self, root, classes=None):
        self.training = classes is None
        found = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        self.classes = found if self.training else classes
        if len(self.classes) < 2:
            raise ValueError("학습 데이터에는 클래스 폴더가 2개 이상 필요합니다.")
        unknown = sorted(set(found) - set(self.classes))
        if unknown:
            raise ValueError(f"학습할 때 없던 클래스입니다: {unknown}")
        self.samples = []
        for index, label in enumerate(self.classes):
            files = sorted(p for p in (root / label).rglob("*")
                           if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not files and self.training:
                raise ValueError(f"{label} 폴더에 학습 이미지가 없습니다.")
            self.samples.extend((p, index) for p in files)
        if not self.samples:
            raise ValueError(f"{root}에 이미지가 없습니다.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as f:
            img = ImageOps.exif_transpose(f).convert("RGB")
        ratio = 256 / min(img.size)
        img = img.resize(tuple(round(v * ratio) for v in img.size), Image.Resampling.BILINEAR)
        if self.training and random.random() < 0.5:
            img = ImageOps.mirror(img)
        x, y = [random.randint(0, v - 224) if self.training else (v - 224) // 2 for v in img.size]
        crop = np.array(img.crop((x, y, x + 224, y + 224)), dtype=np.float32)
        pixels = torch.from_numpy(crop).permute(2, 0, 1) / 255
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (pixels - mean) / std, label


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = correct = topk = 0
    loss_sum = 0.0
    k = min(model.params["logprob"].getint("topk"), len(loader.dataset.classes))
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            labels = labels.to(logits.device)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("손실이 발산했습니다. --lr 값을 줄여보세요.")
            if training:
                loss.backward()
                optimizer.step()
            total += len(labels)
            loss_sum += loss.item() * len(labels)
            guesses = logits.detach().topk(k, dim=1).indices
            correct += (guesses[:, 0] == labels).sum().item()
            topk += (guesses == labels[:, None]).any(1).sum().item()
    report = f"n={total} loss={loss_sum/total:.4f} top-1={correct/total:.2%}"
    if k < len(loader.dataset.classes):
        report += f" top-{k}={topk/total:.2%}"
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "train", "test"])
    parser.add_argument("--data", type=Path, help="클래스별 하위 폴더가 있는 경로")
    parser.add_argument("--checkpoint", type=Path, default=Path("alexnet145.pt"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "dual"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=145)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or not 0 < args.lr < float("inf"):
        parser.error("batch-size, epochs, lr 값은 양수여야 합니다.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.mode == "check":
        model = AlexNet145(device=args.device).eval()
        with torch.no_grad():
            y = model(torch.randn(1, 3, 224, 224))
        if y.shape != (1, 1000) or not torch.isfinite(y).all():
            raise RuntimeError("출력 확인 실패")
        for name in ("conv1a", "pool1a", "conv2a", "pool2a", "conv3a", "conv4a",
                     "conv5a", "pool3a", "fc2048a", "fc2048ba", "fc1000"):
            print(name, model.shapes[name], model.location[name])
        print(f"output={tuple(y.shape)} parameters={sum(p.numel() for p in model.parameters()):,}")
        return

    if not args.data or not args.data.is_dir():
        parser.error("--data에 이미지 폴더 경로를 지정하세요.")
    path = args.checkpoint
    if args.mode == "train":
        if path.exists():
            parser.error("이미 있는 체크포인트입니다. 새 --checkpoint 경로를 지정하세요.")
        dataset = FolderImages(args.data)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        model = AlexNet145(len(dataset.classes), args.device)
        optimizer = model.optimizer(args.lr)
        path.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(args.epochs):
            print(f"train {epoch + 1}/{args.epochs}", end=" ")
            run_epoch(model, loader, optimizer)
        torch.save({"model": model.state_dict(), "classes": dataset.classes}, path)
        print(f"saved {path}")
    else:
        if not path.is_file():
            parser.error("--checkpoint에 학습해서 저장한 파일을 지정하세요.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        dataset = FolderImages(args.data, saved["classes"])
        model = AlexNet145(len(dataset.classes), args.device)
        model.load_state_dict(saved["model"])
        del saved
        run_epoch(model, DataLoader(dataset, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
