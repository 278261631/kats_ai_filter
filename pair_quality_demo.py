# -*- coding: utf-8 -*-
"""外部调用 demo：输入 reference / aligned 两张图片路径，输出 good / bad。

使用前提：
- 当前目录下已有 pair_quality_classifier.py，并且已经训练好模型，如 pair_quality_cnn.pth
- 依赖：torch, torchvision, pillow

示例用法（命令行）：
    C:\\Python\\Python310\\python pair_quality_demo.py --model pair_quality_cnn.pth \
        --ref F:/ai/test/xxx_1_reference.png \
        --aligned F:/ai/test/xxx_2_aligned.png

示例用法（在其他 Python 代码中调用）：
    from pair_quality_demo import classify_pair
    label, prob = classify_pair("pair_quality_cnn.pth", ref_path, aligned_path)
    print(label, prob)  # good / bad 以及置信度
"""

from typing import Tuple

from PIL import Image
import torch
from torchvision import transforms

from pair_quality_classifier import load_trained_model


def classify_pair(model_path: str, ref_path: str, aligned_path: str) -> Tuple[str, float]:
    """给定模型文件和一对图片路径，返回 (label, prob)。

    label: "good" 或 "bad"
    prob:  预测类别的置信度（0~1 浮点数）
    """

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

    label = "good" if pred_label == 1 else "bad"
    return label, prob


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="pair_quality_classifier 外部调用 demo")
    parser.add_argument("--model", required=True, help="模型文件路径，例如 pair_quality_cnn.pth")
    parser.add_argument("--ref", required=True, help="reference 图片路径")
    parser.add_argument("--aligned", required=True, help="aligned 图片路径")

    args = parser.parse_args()

    label, prob = classify_pair(args.model, args.ref, args.aligned)
    print(f"{label} {prob:.4f}")

