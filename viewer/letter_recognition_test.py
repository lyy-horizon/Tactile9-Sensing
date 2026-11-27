#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-recognize tactile handwritten A-Z letter previews with the DeepSeek Vision API.

Expected default dataset:
    <project>/
      letter_recognition_test.py
      data/
        letters/
          char_001/
            preview.png
            metadata.json
          char_002/
            preview.png
          labels.csv                 # recommended ground-truth mapping

labels.csv format:
    folder,label
    char_001,A
    char_002,B

The current Tactile9 Locator v1.2.2 writes folders named char_001, char_002,
and metadata.json does not contain the human label. Therefore the script does
NOT guess labels for these folders. It creates labels_template.csv during
--dry-run; fill it in and rename it to labels.csv.

Alternative labeling:
- Name folders A_001, B_001, ... (the first letter is inferred), or
- Add "label": "A" (or "true_label": "A") to metadata.json, or
- Use labels.csv with columns folder,label or image,label.

The script uses only Python's standard library for HTTP/API calls. Matplotlib
is required only for the confusion-matrix PNG.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PREDICTION_CLASSES = ALPHABET + ["UNKNOWN"]
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = (
    "You are a strict handwritten uppercase English letter classifier. "
    "The image is a normalized trajectory drawing produced by a tactile "
    "handwriting sensor, not necessarily a conventional ink handwriting image. "
    "Classify the single intended uppercase Latin letter from A through Z. "
    "Ignore the background and judge the overall stroke geometry. "
    "If the trace is incomplete, ambiguous, or does not clearly represent one "
    "letter, return UNKNOWN. Do not infer a word or use context. "
    'Return exactly one JSON object: {"label":"A"} where label is one uppercase '
    "letter A-Z or UNKNOWN. Do not include any explanation."
)

RETRYABLE_HTTP_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ALPHABET:
        return text
    return None


def normalize_key(value: str) -> str:
    return str(value).strip().replace("\\", "/").lstrip("./")


def load_label_csv(csv_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return (folder_labels, image_labels)."""
    folder_labels: dict[str, str] = {}
    image_labels: dict[str, str] = {}
    if not csv_path.exists():
        return folder_labels, image_labels

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} 没有 CSV 表头。")
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        label_col = fields.get("label") or fields.get("true_label") or fields.get("ground_truth")
        if not label_col:
            raise ValueError(f"{csv_path} 必须包含 label 列。")

        folder_col = fields.get("folder") or fields.get("folder_name") or fields.get("character_folder")
        image_col = fields.get("image") or fields.get("path") or fields.get("image_path") or fields.get("filename")
        if not folder_col and not image_col:
            raise ValueError(f"{csv_path} 必须包含 folder 或 image/path 列。")

        for line_no, row in enumerate(reader, start=2):
            label = normalize_label(row.get(label_col))
            if not label:
                continue
            if folder_col and row.get(folder_col, "").strip():
                key = Path(normalize_key(row[folder_col])).name
                if key in folder_labels and folder_labels[key] != label:
                    raise ValueError(f"{csv_path}:{line_no} 中目录 {key} 有冲突标签。")
                folder_labels[key] = label
            if image_col and row.get(image_col, "").strip():
                key = normalize_key(row[image_col])
                if key in image_labels and image_labels[key] != label:
                    raise ValueError(f"{csv_path}:{line_no} 中图片 {key} 有冲突标签。")
                image_labels[key] = label

    return folder_labels, image_labels


def metadata_label(image_path: Path, data_root: Path) -> str | None:
    """Look for a label in metadata.json in the image's parent/ancestor folders."""
    current = image_path.parent
    while current == data_root or data_root in current.parents:
        metadata = current / "metadata.json"
        if metadata.is_file():
            try:
                obj = json.loads(metadata.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                obj = {}
            if isinstance(obj, dict):
                for key in ("label", "true_label", "ground_truth", "character_label", "character"):
                    label = normalize_label(obj.get(key))
                    if label:
                        return label
        if current == data_root:
            break
        current = current.parent
    return None


def folder_name_label(folder_name: str) -> str | None:
    """Infer only explicit forms such as A, A_001, A-001, or A001."""
    match = re.fullmatch(r"([A-Za-z])(?:[_-]?\d+)?", folder_name.strip())
    return normalize_label(match.group(1)) if match else None


def discover_samples(data_root: Path, labels_csv: Path) -> list[dict[str, Any]]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"找不到数据目录：{data_root}")

    folder_labels, image_labels = load_label_csv(labels_csv)
    samples: list[dict[str, Any]] = []

    for image_path in sorted(data_root.rglob("*.png")):
        relative = image_path.relative_to(data_root).as_posix()
        parts = Path(relative).parts
        if any(part.lower() in {"recognition_results", "letter_recognition_results", "__pycache__"} for part in parts):
            continue

        folder_name = image_path.parent.name
        label = image_labels.get(relative)
        if label is None:
            label = image_labels.get(image_path.name)
        if label is None:
            label = folder_labels.get(folder_name)
        if label is None:
            label = metadata_label(image_path, data_root)
        if label is None:
            label = folder_name_label(folder_name)

        samples.append({
            "image_path": image_path,
            "relative_path": relative,
            "folder": folder_name,
            "true_label": label or "",
        })

    return samples


def write_labels_template(samples: list[dict[str, Any]], data_root: Path) -> Path | None:
    missing = sorted({s["folder"] for s in samples if not s["true_label"]})
    if not missing:
        return None
    template = data_root / "labels_template.csv"
    if template.exists():
        return template
    with template.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["folder", "label"])
        for folder in missing:
            writer.writerow([folder, ""])
    return template


def image_data_url(image_path: Path) -> str:
    size = image_path.stat().st_size
    if size > 32 * 1024 * 1024:
        raise ValueError(f"图片超过 32 MiB：{image_path}")
    mime, _ = mimetypes.guess_type(image_path.name)
    if mime not in {"image/png", "image/jpeg", "image/gif", "image/webp"}:
        mime = "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def extract_label(response_text: str) -> str:
    """Parse strict JSON first; accept a single unambiguous A-Z token as fallback."""
    text = (response_text or "").strip()
    candidates: list[str] = []

    # Handle plain JSON and fenced JSON.
    json_candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S)
    if fenced:
        json_candidates.insert(0, fenced.group(1))
    for candidate in json_candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            label = str(obj.get("label", "")).strip().upper()
            if label in ALPHABET or label == "UNKNOWN":
                return label

    # Fallback only if the response contains exactly one distinct letter token.
    tokens = re.findall(r"(?<![A-Z])([A-Z])(?![A-Z])", text.upper())
    unique = sorted(set(tokens))
    if len(unique) == 1:
        return unique[0]
    if re.search(r"\bUNKNOWN\b", text, flags=re.I):
        return "UNKNOWN"
    return "UNKNOWN"


def request_deepseek(
    image_path: Path,
    api_key: str,
    model: str,
    base_url: str,
    timeout: float,
    retries: int,
    detail: str,
) -> tuple[str, str, float]:
    """Return (predicted_label, raw_response, elapsed_seconds)."""
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"

    data_url = image_data_url(image_path)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "请识别这张触觉手写轨迹图，只返回规定 JSON。",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": detail},
                    },
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    started = time.monotonic()
    last_error = ""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            content = result["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            raw = str(content).strip()
            return extract_label(raw), raw, time.monotonic() - started

        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                body_text = exc.read().decode("utf-8", errors="replace")[:1500]
            except Exception:
                body_text = ""
            last_error = f"HTTP {status}: {body_text}"
            if status not in RETRYABLE_HTTP_CODES or attempt >= retries:
                break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= retries:
                break

        wait_seconds = min(30.0, 1.5 * (2 ** attempt))
        time.sleep(wait_seconds)

    raise RuntimeError(last_error or "DeepSeek API 请求失败")


def create_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_root / f"run_{stamp}"
    candidate = base
    suffix = 1
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = output_root / f"run_{stamp}_{suffix:02d}"


def write_confusion_matrix(
    output_dir: Path,
    labeled_rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Save a 26x27 CSV and PNG: rows=true A-Z, columns=pred A-Z plus UNKNOWN."""
    matrix = {true: {pred: 0 for pred in PREDICTION_CLASSES} for true in ALPHABET}
    for row in labeled_rows:
        true_label = row["true_label"]
        pred_label = row["predicted_label"]
        if true_label in ALPHABET:
            if pred_label not in PREDICTION_CLASSES:
                pred_label = "UNKNOWN"
            matrix[true_label][pred_label] += 1

    csv_path = output_dir / "confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label"] + PREDICTION_CLASSES)
        for true_label in ALPHABET:
            writer.writerow([true_label] + [matrix[true_label][pred] for pred in PREDICTION_CLASSES])

    png_path = output_dir / "confusion_matrix.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        values = np.array([[matrix[t][p] for p in PREDICTION_CLASSES] for t in ALPHABET])
        fig, ax = plt.subplots(figsize=(17, 14))
        image = ax.imshow(values, interpolation="nearest", aspect="auto")
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Count")
        ax.set(
            xticks=np.arange(len(PREDICTION_CLASSES)),
            yticks=np.arange(len(ALPHABET)),
            xticklabels=PREDICTION_CLASSES,
            yticklabels=ALPHABET,
            xlabel="Predicted label",
            ylabel="True label",
            title="Tactile Letter Recognition — Confusion Matrix",
        )
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor")
        max_value = int(values.max()) if values.size else 0
        threshold = max_value / 2 if max_value else 0
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = int(values[i, j])
                if value:
                    ax.text(j, i, str(value), ha="center", va="center",
                            color="white" if value > threshold else "black", fontsize=7)
        fig.tight_layout()
        fig.savefig(png_path, dpi=180)
        plt.close(fig)
    except ImportError as exc:
        raise RuntimeError(
            "生成混淆矩阵 PNG 需要 matplotlib。请执行：python -m pip install matplotlib"
        ) from exc

    return csv_path, png_path


def save_summary(output_dir: Path, rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    labeled = [r for r in rows if r["true_label"] in ALPHABET]
    correct = sum(r["correct"] == "1" for r in labeled)
    covered = sum(r["predicted_label"] in ALPHABET for r in labeled)
    valid_correct = sum(
        r["correct"] == "1" and r["predicted_label"] in ALPHABET for r in labeled
    )
    errors = sum(bool(r["error"]) for r in rows)

    per_class: dict[str, dict[str, Any]] = {}
    for label in ALPHABET:
        subset = [r for r in labeled if r["true_label"] == label]
        per_class[label] = {
            "total": len(subset),
            "correct": sum(r["correct"] == "1" for r in subset),
            "accuracy": (
                sum(r["correct"] == "1" for r in subset) / len(subset)
                if subset else None
            ),
        }

    summary = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "total_images": len(rows),
        "labeled_images": len(labeled),
        "unlabeled_images": len(rows) - len(labeled),
        "api_errors": errors,
        "correct": correct,
        "accuracy_including_unknown_as_wrong": correct / len(labeled) if labeled else None,
        "prediction_coverage": covered / len(labeled) if labeled else None,
        "accuracy_when_not_unknown": valid_correct / covered if covered else None,
        "per_class": per_class,
        "note": (
            "UNKNOWN counts as incorrect in overall accuracy. Unlabeled images are "
            "excluded from accuracy and confusion matrix."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def dry_run(samples: list[dict[str, Any]], data_root: Path, labels_csv: Path) -> int:
    print(f"数据目录：{data_root}")
    print(f"标签文件：{labels_csv}")
    print(f"发现 PNG：{len(samples)} 张")
    labeled = [s for s in samples if s["true_label"]]
    missing = [s for s in samples if not s["true_label"]]
    print(f"已识别标签：{len(labeled)} 张")
    print(f"缺少标签：{len(missing)} 张")

    for sample in samples[:20]:
        label = sample["true_label"] or "未标注"
        print(f"  [{label:>3}] {sample['relative_path']}")
    if len(samples) > 20:
        print(f"  ... 另有 {len(samples) - 20} 张")

    template = write_labels_template(samples, data_root)
    if template:
        print(f"\n已生成标签模板：{template}")
        print("请填写每个目录对应的真实字母，然后将 labels_template.csv 重命名为 labels.csv。")
    if not samples:
        print("\n没有发现 PNG。请确认 v1.2.2 字母已保存到 data/letters/<char_xxx>/preview.png。")
        return 2
    if missing:
        print("\n注意：没有真实标签的样本仍可调用 API，但不能用于准确率和混淆矩阵统计。")
    print("\nDry-run 完成：未调用 API，未消耗 API 额度。")
    return 0


def run_batch(args: argparse.Namespace, samples: list[dict[str, Any]]) -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("错误：未设置环境变量 DEEPSEEK_API_KEY。", file=sys.stderr)
        print("PowerShell 示例：$env:DEEPSEEK_API_KEY=\"你的 API Key\"", file=sys.stderr)
        return 2

    if args.limit:
        samples = samples[:args.limit]
    if not samples:
        print("没有可识别的 PNG。")
        return 2

    output_dir = create_run_dir(args.output_dir)
    predictions_path = output_dir / "predictions.csv"
    fieldnames = [
        "image_path", "folder", "true_label", "predicted_label",
        "correct", "latency_seconds", "raw_response", "error", "model",
    ]
    rows: list[dict[str, Any]] = []

    print(f"模型：{args.model}")
    print(f"待识别：{len(samples)} 张")
    print(f"结果目录：{output_dir}")
    print("API Key：已读取（不会写入日志或结果文件）\n")

    with predictions_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        f.flush()

        for index, sample in enumerate(samples, start=1):
            row = {
                "image_path": sample["relative_path"],
                "folder": sample["folder"],
                "true_label": sample["true_label"],
                "predicted_label": "UNKNOWN",
                "correct": "",
                "latency_seconds": "",
                "raw_response": "",
                "error": "",
                "model": args.model,
            }
            try:
                predicted, raw, latency = request_deepseek(
                    sample["image_path"],
                    api_key=api_key,
                    model=args.model,
                    base_url=args.base_url,
                    timeout=args.timeout,
                    retries=args.retries,
                    detail=args.detail,
                )
                row["predicted_label"] = predicted
                row["raw_response"] = raw
                row["latency_seconds"] = f"{latency:.3f}"
                if sample["true_label"]:
                    row["correct"] = "1" if predicted == sample["true_label"] else "0"
                print(
                    f"[{index:>4}/{len(samples)}] "
                    f"true={sample['true_label'] or '-':>7} "
                    f"pred={predicted:>7} "
                    f"{latency:.2f}s"
                )
            except Exception as exc:
                # Do not print request headers or API key.
                row["error"] = str(exc)[:2000]
                if sample["true_label"]:
                    row["correct"] = "0"
                print(
                    f"[{index:>4}/{len(samples)}] "
                    f"true={sample['true_label'] or '-':>7} "
                    f"pred=ERROR  {type(exc).__name__}: {exc}"
                )

            rows.append(row)
            writer.writerow(row)

            # Batch size controls checkpoint flush frequency; calls remain sequential.
            if index % args.batch_size == 0:
                f.flush()
            if index < len(samples) and args.delay > 0:
                time.sleep(args.delay)

        f.flush()

    labeled_rows = [r for r in rows if r["true_label"] in ALPHABET]
    try:
        write_confusion_matrix(output_dir, labeled_rows)
    except RuntimeError as exc:
        print(f"\n警告：{exc}", file=sys.stderr)

    summary = save_summary(output_dir, rows, args.model)
    print("\n========== 汇总 ==========")
    print(f"图片总数：{summary['total_images']}")
    print(f"有标签样本：{summary['labeled_images']}")
    print(f"API 错误：{summary['api_errors']}")
    if summary["accuracy_including_unknown_as_wrong"] is None:
        print("准确率：无法计算（没有真实标签）")
    else:
        print(f"准确率（UNKNOWN 按错误计）：{summary['accuracy_including_unknown_as_wrong']:.2%}")
        print(f"预测覆盖率（非 UNKNOWN）：{summary['prediction_coverage']:.2%}")
        print(f"非 UNKNOWN 样本准确率：{summary['accuracy_when_not_unknown']:.2%}"
              if summary["accuracy_when_not_unknown"] is not None else "非 UNKNOWN 样本准确率：N/A")
    print(f"\n预测明细：{predictions_path}")
    print(f"汇总：{output_dir / 'summary.json'}")
    print(f"混淆矩阵：{output_dir / 'confusion_matrix.csv'} / .png")
    return 0


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="批量调用 DeepSeek Vision 识别触觉手写 A-Z，并计算准确率和混淆矩阵。"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=script_dir / "data" / "letters",
        help="字母数据目录（默认：脚本目录/data/letters）",
    )
    parser.add_argument(
        "--labels", type=Path, default=None,
        help="标签 CSV（默认：data/letters/labels.csv）",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "data" / "letter_recognition_results",
        help="识别结果根目录",
    )
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--detail", choices=["low", "high", "original", "auto"], default="original")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.8, help="每次 API 调用后的间隔秒数")
    parser.add_argument("--batch-size", type=int, default=10, help="每处理多少张图片刷新一次 CSV")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 张，用于小批量试运行")
    parser.add_argument("--dry-run", action="store_true", help="只检查图片与标签，不调用 API")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        print("--batch-size 必须大于 0。", file=sys.stderr)
        return 2
    if args.retries < 0:
        print("--retries 不能小于 0。", file=sys.stderr)
        return 2
    if args.delay < 0:
        print("--delay 不能小于 0。", file=sys.stderr)
        return 2

    data_root = args.data_dir.resolve()
    labels_csv = (args.labels or (data_root / "labels.csv")).resolve()

    try:
        samples = discover_samples(data_root, labels_csv)
    except Exception as exc:
        print(f"数据集检查失败：{exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        return dry_run(samples, data_root, labels_csv)
    return run_batch(args, samples)


if __name__ == "__main__":
    raise SystemExit(main())
