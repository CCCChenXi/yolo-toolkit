#!/usr/bin/env python
"""用 YOLO 权重给一批图片做“预标注”，产出的文件标注台可以直接导入。

它只写 `data/prelabel/`，**不碰正式标注**。流程：

    python tools/prelabel.py --weights runs/xxx/weights/best.pt --device cpu
    python annotator/app.py --seed        # 或在页面点「文件夹 → 导入预标注」

产物格式与标注台完全一致：

    data/prelabel/<stem>.txt    YOLO：class_id cx cy w h（归一化）
    data/prelabel/<stem>.json   像素坐标 + origin=prelabel + conf + model

类别对齐
--------
`class_id` 必须和 `data/classes.json` 一致，否则导入后框会错类。
所以第一次运行时会：

  - `classes.json` 不存在 → 按模型 names 自动创建；
  - 已存在但和模型 names 不同 → **直接中止**，不做任何写入。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT / "annotator"))

import classes as CLS  # noqa: E402

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def imread_u(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def rel_to_root(path: Path) -> str:
    try:
        return path.relative_to(APP_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def model_class_names(model) -> list[str]:
    names = getattr(model, "names", {}) or {}
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    return [str(n) for n in names]


def main() -> int:
    ap = argparse.ArgumentParser(description="用 YOLO 权重批量生成预标注")
    ap.add_argument("--weights", required=True, help="YOLO 权重 .pt")
    ap.add_argument("--images", default=str(APP_ROOT / "data" / "images"),
                    help="图片目录（默认 data/images）")
    ap.add_argument("--out", default=str(APP_ROOT / "data" / "prelabel"),
                    help="预标注输出目录（默认 data/prelabel）")
    ap.add_argument("--classes", default=str(APP_ROOT / "data" / "classes.json"),
                    help="类别定义（默认 data/classes.json）")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0", help="0 = 第一块 GPU；cpu = 不用 GPU")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的预标注")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"❌ 找不到权重：{weights}")
        return 1
    images_dir = Path(args.images)
    if not images_dir.is_dir():
        print(f"❌ 找不到图片目录：{images_dir}")
        return 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes_file = Path(args.classes)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ 需要 ultralytics：pip install -r requirements-playground.txt")
        return 1

    images = sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        print(f"❌ {images_dir} 下没有图片")
        return 1

    print(f"加载权重：{weights}")
    model = YOLO(str(weights))
    names = model_class_names(model)

    # ---- 类别对齐（顺序即 id） ----
    if classes_file.exists():
        existing = [n for _, n, _ in CLS.load_from_disk(classes_file)]
        if existing != names:
            print("❌ 类别不一致，已中止（没有写入任何文件）")
            print(f"   {classes_file}: {existing}")
            print(f"   模型 names      : {names}")
            print("   → 用 --classes 指向匹配的类别文件，或先在标注台里改成同一套类别。")
            return 2
        print(f"类别对齐：{classes_file}（{len(names)} 类）")
    else:
        CLS.save_to_disk([(n, "") for n in names], classes_file)
        print(f"类别文件不存在，已按模型 names 创建：{classes_file}（{len(names)} 类）")

    name_to_id = {n: i for i, n in enumerate(names)}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    done = skipped = 0
    total_boxes = 0
    t0 = time.perf_counter()

    for i, src in enumerate(images, 1):
        stem = src.stem
        txt_path = out_dir / f"{stem}.txt"
        json_path = out_dir / f"{stem}.json"
        if (txt_path.exists() or json_path.exists()) and not args.force:
            skipped += 1
            continue

        img = imread_u(src)
        if img is None:
            print(f"⚠️ 跳过（解码失败）：{src}")
            skipped += 1
            continue
        h, w = img.shape[:2]

        try:
            res = model.predict(img, imgsz=args.imgsz, conf=args.conf,
                                device=args.device, verbose=False)[0]
        except Exception as e:
            print(f"⚠️ 推理失败，跳过 {src.name}：{type(e).__name__}: {e}")
            skipped += 1
            continue

        boxes = []
        for b in res.boxes:
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[0].tolist())
            cid = int(b.cls.item())
            cls_name = names[cid] if 0 <= cid < len(names) else str(cid)
            if cls_name not in name_to_id:
                continue
            x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
            y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            boxes.append({
                "cls": cls_name,
                "id": name_to_id[cls_name],
                "x0": round(x0, 1), "y0": round(y0, 1),
                "x1": round(x1, 1), "y1": round(y1, 1),
                "origin": "prelabel",
                "conf": round(float(b.conf.item()), 2),
                "method": "yolo",
            })

        lines = []
        for b in boxes:
            cx = (b["x0"] + b["x1"]) / 2 / w
            cy = (b["y0"] + b["y1"]) / 2 / h
            bw = (b["x1"] - b["x0"]) / w
            bh = (b["y1"] - b["y0"]) / h
            lines.append(f"{b['id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        write_text(txt_path, "\n".join(lines) + ("\n" if lines else ""))

        meta = {
            "image": rel_to_root(src),
            "size": [w, h],
            "theme": "unknown",
            "page": "unknown",
            "tag": src.parent.name,
            "reviewed": False,
            "reviewed_at": "",
            "updated_at": now,
            "model": str(weights),
            "boxes": boxes,
        }
        write_text(json_path, json.dumps(meta, ensure_ascii=False, indent=1))

        done += 1
        total_boxes += len(boxes)
        if done % 20 == 0 or i == len(images):
            speed = done / max(0.001, time.perf_counter() - t0)
            print(f"  进度 {i}/{len(images)} · 已写 {done} · {total_boxes} 框 · {speed:.1f} 张/秒")

    print("=" * 60)
    print(f"完成：写入 {done} 张 / 跳过 {skipped} 张 / 共 {total_boxes} 个框")
    print(f"输出：{out_dir}")
    print("下一步：在标注台点「文件夹 → 导入预标注」，或运行")
    print(f"  python annotator/app.py --seed --prelabel {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
