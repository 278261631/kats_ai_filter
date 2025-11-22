# -*- coding: utf-8 -*-
"""
根据 F:\AI\good 和 F:\AI\bad 目录中的 *_reference.png / *_aligned.png 成对图片，
训练一个模型自动判断这是好的样本还是坏的样本。

使用方法示例（在仓库根目录 E:/github/kats_ai_filter 下，Python 3.10）：

1. 训练模型（建议命令）：
   C:\Python\Python310\python pair_quality_classifier.py train --data_root F:/AI --epochs 20

2. 在全部 F:/AI 上验证：
   C:\Python\Python310\python pair_quality_classifier.py eval --model pair_quality_cnn.pth --data_root F:/AI

3. 在测试目录 E:/ai/test 上生成可视化结果：
   C:\Python\Python310\python pair_quality_classifier.py visualize --model pair_quality_cnn.pth --data_root E:/ai/test --output_dir E:/ai/test_vis

4. 预测单个样本（命令行）：
   C:\Python\Python310\python pair_quality_classifier.py predict \
       --model pair_quality_cnn.pth \
       --ref F:/AI/good/xxx_1_reference.png \
       --aligned F:/AI/good/xxx_2_aligned.png

依赖：
    C:\Python\Python310\python -m pip install torch torchvision pillow matplotlib

注意：这里只使用 reference 和 aligned 的差异图像作为输入特征。
"""

import os
import argparse
from typing import List, Tuple, Optional

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import matplotlib.pyplot as plt



def _make_pair_key(filename: str, suffix: str) -> str:
    """根据文件名生成配对 key，使 `_1_reference` / `_2_aligned` 这样的成对文件能匹配到一起。"""
    lower = filename.lower()
    if not lower.endswith(suffix):
        return ""
    base = lower[: -len(suffix)]
    # 如果末尾是 `_1` 或 `_2`，去掉这一段，使 reference / aligned 使用同一个 key
    if len(base) > 2 and base[-2] == "_" and base[-1] in "12":
        base = base[:-2]
    return base



class PairDiffDataset(Dataset):
    """根据 *_reference.png / *_aligned.png 对构建数据集。

    目录结构：
        root_dir/
            good/
                xxx_reference.png
                xxx_aligned.png
                ...
            bad/
                yyy_reference.png
                yyy_aligned.png
                ...
    """

    def __init__(self, root_dir: str, image_size: int = 224) -> None:
        self.root_dir = root_dir
        self.image_size = image_size
        self.samples: List[Tuple[str, str, int]] = []

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

        for class_name, label in [("good", 1), ("bad", 0)]:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            ref_map = {}
            aligned_map = {}

            for fname in os.listdir(class_dir):
                lower = fname.lower()
                if lower.endswith("_reference.png"):
                    key = _make_pair_key(fname, "_reference.png")
                    if key:
                        ref_map[key] = os.path.join(class_dir, fname)
                elif lower.endswith("_aligned.png"):
                    key = _make_pair_key(fname, "_aligned.png")
                    if key:
                        aligned_map[key] = os.path.join(class_dir, fname)

            for key, ref_path in ref_map.items():
                aligned_path = aligned_map.get(key)
                if aligned_path and os.path.isfile(ref_path) and os.path.isfile(aligned_path):
                    self.samples.append((ref_path, aligned_path, label))

        if not self.samples:
            raise RuntimeError(
                f"在 {root_dir} 中没有找到任何 *_reference.png / *_aligned.png 成对图片，请确认路径与命名是否正确。"
            )

        print(f"[数据集] 总样本数: {len(self.samples)} (good/bad 混合)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ref_path, aligned_path, label = self.samples[idx]

        ref_img = Image.open(ref_path).convert("RGB")
        aligned_img = Image.open(aligned_path).convert("RGB")

        ref_tensor = self.transform(ref_img)
        aligned_tensor = self.transform(aligned_img)

        # 使用差异图像作为输入：aligned - reference，形状为 [3, H, W]
        diff = aligned_tensor - ref_tensor

        return diff, torch.tensor(label, dtype=torch.long)


class SimpleCNN(nn.Module):
    """简单的 CNN 分类器，输入为 3 通道差异图像。"""

    def __init__(self, image_size: int = 224) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # 计算展平后的特征维度：224 -> 112 -> 56 -> 28
        feature_size = image_size // 8
        flattened_dim = 64 * feature_size * feature_size

        self.fc1 = nn.Linear(flattened_dim, 128)
        self.fc2 = nn.Linear(128, 2)  # 输出 good / bad 两类

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def train_model(
    data_root: str,
    image_size: int = 224,
    batch_size: int = 8,
    epochs: int = 10,
    lr: float = 1e-3,
    model_out: str = "pair_quality_cnn.pth",
) -> None:
    """训练模型并保存到 model_out。"""

    dataset = PairDiffDataset(root_dir=data_root, image_size=image_size)

    n_total = len(dataset)
    if n_total >= 5:
        val_size = max(1, int(n_total * 0.2))
        train_size = n_total - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        print(f"[划分] 训练集: {train_size}, 验证集: {val_size}")
    else:
        train_dataset = dataset
        val_dataset = None
        print(f"[划分] 数据量较小({n_total})，不再单独划分验证集。")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = (
        DataLoader(val_dataset, batch_size=batch_size)
        if val_dataset is not None
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] 使用: {device}")

    model = SimpleCNN(image_size=image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc: float = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # 验证
        val_acc = 0.0
        if val_loader is not None:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    outputs = model(inputs)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            val_acc = val_correct / max(val_total, 1)

        print(
            f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.4f}, "
            f"train_acc: {train_acc:.4f}, val_acc: {val_acc:.4f}"
        )

        if val_loader is not None and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": image_size,
                },
                model_out,
            )
            print(f"[保存] 新的最佳模型，val_acc = {best_val_acc:.4f} 保存到 {model_out}")
        elif val_loader is None:
            # 没有验证集时，每个 epoch 都覆盖保存一份
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": image_size,
                },
                model_out,
            )
            print(f"[保存] 已保存模型到 {model_out}")

    if val_loader is not None:
        print(f"[完成] 训练结束，最佳验证准确率: {best_val_acc:.4f}")
    else:
        print("[完成] 训练结束（未划分验证集）。")


def load_trained_model(model_path: str, device: Optional[torch.device] = None):
    """加载已训练模型和对应的 image_size。"""

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device)
    image_size = checkpoint.get("image_size", 224)

    model = SimpleCNN(image_size=image_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, device, image_size


def predict_single(
    model_path: str,
    ref_path: str,
    aligned_path: str,
) -> None:
    """对单个 reference / aligned 图片对进行预测并打印结果。"""

    model, device, image_size = load_trained_model(model_path)

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    ref_img = Image.open(ref_path).convert("RGB")
    aligned_img = Image.open(aligned_path).convert("RGB")

    ref_tensor = transform(ref_img)
    aligned_tensor = transform(aligned_img)
    diff = aligned_tensor - ref_tensor

    x = diff.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_label = int(torch.argmax(probs).item())
        prob = float(probs[pred_label].item())

    label_name = "good" if pred_label == 1 else "bad"
    print(f"预测结果: {label_name}, 置信度: {prob:.4f}")



def evaluate_model(model_path: str, data_root: str, batch_size: int = 8) -> None:
    """在带 good/bad 目录结构的数据集上验证整体效果并输出混淆矩阵。"""

    model, device, image_size = load_trained_model(model_path)
    dataset = PairDiffDataset(root_dir=data_root, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.append(predicted.cpu())
            all_labels.append(labels.cpu())

    if not all_labels:
        print("[验证] 没有样本可用于验证。")
        return

    y_true = torch.cat(all_labels)
    y_pred = torch.cat(all_preds)
    total = y_true.size(0)
    correct = (y_pred == y_true).sum().item()
    acc = correct / max(total, 1)

    cm = torch.zeros(2, 2, dtype=torch.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    print(f"[验证] 样本数: {total}, 准确率: {acc:.4f}")
    print("[验证] 混淆矩阵 (行=真值, 列=预测, 顺序: bad(0), good(1))")
    print("          pred_bad(0)  pred_good(1)")
    print(f"true_bad(0)    {cm[0, 0]:4d}         {cm[0, 1]:4d}")
    print(f"true_good(1)   {cm[1, 0]:4d}         {cm[1, 1]:4d}")


def _collect_pairs_from_dir(root_dir: str):
    """从任意目录结构中收集 *_reference.png / *_aligned.png 成对图片。

    若子目录名为 good/bad，则同时附带标签信息；否则标签为 None。
    返回: List[(ref_path, aligned_path, label_or_None)]
    """

    pairs = []
    for dirpath, _, filenames in os.walk(root_dir):
        ref_map = {}
        aligned_map = {}
        for fname in filenames:
            lower = fname.lower()
            if lower.endswith("_reference.png"):
                key = _make_pair_key(fname, "_reference.png")
                if key:
                    ref_map[key] = os.path.join(dirpath, fname)
            elif lower.endswith("_aligned.png"):
                key = _make_pair_key(fname, "_aligned.png")
                if key:
                    aligned_map[key] = os.path.join(dirpath, fname)

        # 目录名决定是否有标签
        label = None
        dirname = os.path.basename(dirpath).lower()
        if dirname == "good":
            label = 1
        elif dirname == "bad":
            label = 0

        for key, ref_path in ref_map.items():
            aligned_path = aligned_map.get(key)
            if aligned_path is None:
                continue
            pairs.append((ref_path, aligned_path, label))

    return pairs


def visualize_directory(
    model_path: str,
    data_root: str,
    output_dir: str,
    max_samples: Optional[int] = None,
) -> None:
    """对 data_root 下的所有图片对做预测，并把 reference/aligned/差分 和预测结果画到 PNG 中。

    - 若 data_root 下存在 good / bad 子目录，则会在标题中同时显示真值标签。
    - 适用于测试目录，例如 E:/ai/test。
    """

    model, device, image_size = load_trained_model(model_path)
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    pairs = _collect_pairs_from_dir(data_root)
    if not pairs:
        raise RuntimeError(f"在 {data_root} 下没有找到任何 *_reference.png / *_aligned.png 成对图片。")

    if max_samples is not None:
        pairs = pairs[: max_samples]

    os.makedirs(output_dir, exist_ok=True)

    for idx, (ref_path, aligned_path, label) in enumerate(pairs):
        ref_img = Image.open(ref_path).convert("RGB")
        aligned_img = Image.open(aligned_path).convert("RGB")

        ref_tensor = transform(ref_img)
        aligned_tensor = transform(aligned_img)
        diff = aligned_tensor - ref_tensor

        x = diff.unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)[0]
            pred_label = int(torch.argmax(probs).item())
            prob = float(probs[pred_label].item())

        pred_name = "good" if pred_label == 1 else "bad"
        true_name = None
        if label is not None:
            true_name = "good" if label == 1 else "bad"

        diff_vis = diff.abs().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(ref_img)
        axes[0].set_title("reference")
        axes[0].axis("off")
        axes[1].imshow(aligned_img)
        axes[1].set_title("aligned")
        axes[1].axis("off")
        axes[2].imshow(diff_vis)
        axes[2].set_title("abs diff")
        axes[2].axis("off")

        title = f"pred: {pred_name} ({prob:.3f})"
        if true_name is not None:
            title += f" | true: {true_name}"
        fig.suptitle(title)
        fig.tight_layout()

        base = os.path.basename(ref_path)
        if base.lower().endswith("_reference.png"):
            base = base[: -len("_reference.png")]
        out_path = os.path.join(output_dir, f"{idx:04d}_{base}_vis.png")
        fig.savefig(out_path)
        plt.close(fig)

    print(f"[可视化] 共生成 {len(pairs)} 张可视化结果，输出目录: {output_dir}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="根据 reference/aligned 差异来识别好/坏样本的分类器",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 训练命令
    train_parser = subparsers.add_parser("train", help="训练模型")
    train_parser.add_argument(
        "--data_root",
        type=str,
        default="F:/AI",
        help="数据根目录，包含 good / bad 子目录",
    )
    train_parser.add_argument(
        "--image_size", type=int, default=224, help="输入图像统一缩放到的尺寸"
    )
    train_parser.add_argument(
        "--batch_size", type=int, default=8, help="训练 batch size"
    )
    train_parser.add_argument(
        "--epochs", type=int, default=10, help="训练轮数"
    )
    train_parser.add_argument(
        "--lr", type=float, default=1e-3, help="学习率"
    )
    train_parser.add_argument(
        "--model_out",
        type=str,
        default="pair_quality_cnn.pth",
        help="保存模型的路径",
    )

    # 预测命令
    pred_parser = subparsers.add_parser("predict", help="预测单个样本")
    pred_parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    pred_parser.add_argument(
        "--ref", type=str, required=True, help="reference 图片路径"
    )
    pred_parser.add_argument(
        "--aligned", type=str, required=True, help="aligned 图片路径"
    )

    # 验证命令
    eval_parser = subparsers.add_parser("eval", help="在指定数据集上验证并给出准确率")
    eval_parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    eval_parser.add_argument(
        "--data_root",
        type=str,
        default="F:/AI",
        help="数据根目录，包含 good / bad 子目录",
    )
    eval_parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="验证 batch size",
    )

    # 可视化命令
    vis_parser = subparsers.add_parser(
        "visualize", help="对目录中的图片对进行预测并生成可视化结果"
    )
    vis_parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    vis_parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="待预测图片所在根目录（例如 E:/ai/test）",
    )
    vis_parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="可视化结果输出目录（会自动创建）",
    )
    vis_parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="最多可视化多少个样本（默认全部）",
    )

    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    if args.command == "train":
        train_model(
            data_root=args.data_root,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            model_out=args.model_out,
        )
    elif args.command == "predict":
        predict_single(
            model_path=args.model,
            ref_path=args.ref,
            aligned_path=args.aligned,
        )
    elif args.command == "eval":
        evaluate_model(
            model_path=args.model,
            data_root=args.data_root,
            batch_size=args.batch_size,
        )
    elif args.command == "visualize":
        visualize_directory(
            model_path=args.model,
            data_root=args.data_root,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

