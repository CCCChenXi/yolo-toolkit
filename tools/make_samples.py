#!/usr/bin/env python
"""生成合成示例图（不包含任何真实截图）。

产物：
    samples/<name>.png         原图（点开示例时加载）
    samples/thumbs/<name>.jpg  缩略图（侧栏卡片用）
    samples/samples.json       示例清单（名称 / 显示标签）

用法：
    python tools/make_samples.py            # 已存在则跳过
    python tools/make_samples.py --force    # 重新生成
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

W, H = 900, 620
BG = (246, 247, 250)
SIDE = (235, 238, 243)
LINE = (214, 219, 227)
INK = (58, 66, 82)
MUTED = (150, 158, 172)
ACCENT = (76, 132, 245)
GREEN = (46, 190, 130)
WHITE = (255, 255, 255)


def rounded(img, x0, y0, x1, y1, color, radius=10, thickness=-1):
    cv2.rectangle(img, (x0 + radius, y0), (x1 - radius, y1), color, thickness)
    cv2.rectangle(img, (x0, y0 + radius), (x1, y1 - radius), color, thickness)
    for cx, cy in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                   (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(img, (cx, cy), radius, color, thickness)


def text(img, s, x, y, scale=0.42, color=INK, bold=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold,
                cv2.LINE_AA)


def imwrite(path: Path, img: np.ndarray, ext: str = ".png", quality: int = 86) -> None:
    """cv2.imwrite 在 Windows 上对非 ASCII 路径会静默失败，这里走 imencode。"""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def bar(img, x, y, w, h=8, color=LINE):
    """用一条圆角灰条代表文字 / 占位内容。"""
    rounded(img, x, y, x + w, y + h, color, radius=max(3, h // 2))


def frame(img, title: str, dark: bool = False):
    bg = (32, 36, 44) if dark else BG
    panel = (44, 49, 59) if dark else WHITE
    line = (68, 74, 86) if dark else LINE
    ink = (222, 227, 236) if dark else INK
    muted = (140, 148, 162) if dark else MUTED
    img[:] = bg
    # 顶部标题栏
    rounded(img, 24, 20, W - 24, 66, panel, 12)
    cv2.circle(img, (46, 43), 7, ACCENT, -1)
    text(img, title, 64, 49, 0.5, ink, 1)
    cv2.circle(img, (W - 46, 43), 5, muted, -1)
    return panel, line, ink, muted


def draw_chat(dark: bool = False) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    panel, line, ink, muted = frame(img, "Demo Chat", dark)

    # 左导航
    rounded(img, 24, 78, 84, H - 24, SIDE if not dark else (38, 43, 52), 12)
    for i in range(4):
        cv2.circle(img, (54, 112 + i * 52), 12, ACCENT if i == 0 else muted, -1 if i == 0 else 2)

    # 会话列表
    rounded(img, 96, 78, 356, H - 24, panel, 12)
    text(img, "Chats", 112, 104, 0.48, ink, 1)
    for i in range(5):
        y = 124 + i * 92
        if y + 72 > H - 36:
            break
        cv2.circle(img, (134, y + 24), 18, (206, 214, 228) if not dark else (58, 64, 76), -1)
        bar(img, 162, y + 7, 120 + (i % 3) * 18, 9, ink if i == 0 else muted)
        bar(img, 162, y + 28, 150 + (i % 2) * 20, 8)
        bar(img, 162, y + 48, 100, 7)
        if i == 0:
            rounded(img, 100, y - 8, 352, y + 66, (238, 243, 255) if not dark else (54, 63, 82), 10, 2)
        cv2.line(img, (100, y + 74), (352, y + 74), line, 1)

    # 聊天区
    rounded(img, 368, 78, W - 24, H - 24, panel, 12)
    bar(img, 392, 96, 120, 10, ink)
    bar(img, 392, 116, 80, 7, muted)
    cv2.line(img, (368, 138), (W - 24, 138), line, 1)

    bubbles = [(400, 160, 250, 52, False), (470, 228, 300, 66, False),
               (540, 310, 230, 48, True), (500, 374, 280, 60, False),
               (560, 450, 200, 44, True)]
    for (x, y, w, h, mine) in bubbles:
        color = (232, 240, 255) if mine else ((58, 64, 76) if dark else (240, 242, 246))
        rounded(img, x, y, x + w, y + h, color, 12)
        bar(img, x + 18, y + 16, w - 60, 8, ink if not dark else (210, 216, 226))
        bar(img, x + 18, y + 32, max(40, w - 110), 7, muted)

    # 输入区
    rounded(img, 392, H - 96, W - 44, H - 44, (242, 244, 248) if not dark else (38, 43, 52), 14)
    cv2.circle(img, (W - 76, H - 70), 16, ACCENT, -1)
    bar(img, 412, H - 78, 260, 9, muted)
    return img


def draw_list(dark: bool = False) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    panel, line, ink, muted = frame(img, "Demo Directory", dark)

    rounded(img, 24, 78, W - 24, H - 24, panel, 12)
    text(img, "Contacts", 48, 108, 0.52, ink, 1)
    rounded(img, 48, 126, 380, 160, (242, 244, 248) if not dark else (38, 43, 52), 10)
    cv2.circle(img, (66, 143), 6, muted, 2)
    bar(img, 82, 139, 120, 8, muted)

    for i in range(7):
        y = 184 + i * 56
        if y + 42 > H - 40:
            break
        cv2.circle(img, (68, y + 18), 16, (206, 214, 228) if not dark else (58, 64, 76), -1)
        bar(img, 94, y + 8, 110 + (i % 4) * 22, 9, ink if i < 2 else muted)
        bar(img, 94, y + 26, 180 + (i % 3) * 26, 7)
        cv2.line(img, (48, y + 46), (380, y + 46), line, 1)

    # 右侧详情
    cv2.line(img, (410, 100), (410, H - 44), line, 1)
    cv2.circle(img, (500, 170), 42, (206, 214, 228) if not dark else (58, 64, 76), -1)
    bar(img, 560, 150, 150, 11, ink)
    bar(img, 560, 174, 110, 8, muted)
    for i in range(4):
        bar(img, 440, 244 + i * 34, 380 - i * 30, 8)
    rounded(img, 440, H - 110, 560, H - 66, ACCENT, 12)
    text(img, "Message", 468, H - 82, 0.42, WHITE, 1)
    return img


def draw_form(dark: bool = False) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    panel, line, ink, muted = frame(img, "Demo Form", dark)

    rounded(img, 150, 90, W - 150, H - 34, panel, 14)
    text(img, "Settings", 180, 126, 0.55, ink, 1)
    bar(img, 180, 146, 210, 7, muted)

    labels = ["Name", "Email", "Role"]
    for i, lab in enumerate(labels):
        y = 186 + i * 76
        text(img, lab, 180, y, 0.4, muted, 1)
        rounded(img, 180, y + 10, W - 180, y + 52, (245, 247, 250) if not dark else (38, 43, 52), 9)
        bar(img, 196, y + 27, 160 + i * 30, 8, ink)

    rounded(img, 180, 424, 322, 470, ACCENT, 10)
    text(img, "Save", 224, 452, 0.46, WHITE, 1)
    rounded(img, 338, 424, 470, 470, (232, 236, 243) if not dark else (52, 58, 70), 10)
    text(img, "Cancel", 372, 452, 0.46, ink, 1)

    text(img, "Synthetic sample - no real data", 180, H - 56, 0.38, muted, 1)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="生成合成示例图")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    args = ap.parse_args()

    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / "thumbs").mkdir(parents=True, exist_ok=True)

    specs = [
        ("demo-chat-light.png", "合成示例 · 浅色对话", lambda: draw_chat(False)),
        ("demo-chat-dark.png", "合成示例 · 深色对话", lambda: draw_chat(True)),
        ("demo-list.png", "合成示例 · 列表", lambda: draw_list(False)),
        ("demo-form.png", "合成示例 · 表单", lambda: draw_form(False)),
    ]

    entries = []
    for name, label, draw in specs:
        path = SAMPLES / name
        if path.exists() and not args.force:
            entries.append({"file": name, "label": label})
            print(f"跳过（已存在）: {name}")
            continue
        img = draw()
        imwrite(path, img, ".png")
        thumb = cv2.resize(img, (300, round(H * 300 / W)), interpolation=cv2.INTER_AREA)
        imwrite(SAMPLES / "thumbs" / f"{Path(name).stem}.jpg", thumb, ".jpg")
        entries.append({"file": name, "label": label})
        print(f"生成: {name}")

    (SAMPLES / "samples.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"清单: {SAMPLES / 'samples.json'}（{len(entries)} 张）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
