"""检测类别定义 —— 单一事实源。

两类数据源，优先级从高到低：
  1. `data/classes.json`（**标注台里改出来的**，可增删改名，随项目走）
  2. 本文件的 `DEFAULT_CLASSES`（全新项目的出厂默认）

`annotator/app.py` 用它做类别面板，`playground/server.py` 在读 YOLO txt
标注时也读同一份文件，所以两个工具共享同一套 class id。

⚠️ **顺序即 class id**。在标注台「管理类别」里保存时，会按**类别名**重映射
   `data/labels/` 与 `data/prelabel/` 下的所有标注（改顺序 / 删类别都能对齐），
   删除的类别对应的框会被丢弃（保存前会先把整份标注备份到 `data/.history/_classes-*`）。
   手改 `classes.json` 而不跑迁移 = 让现有标注的 id 悄悄错位，**不要这么干**。
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
CLASSES_FILE = APP_ROOT / "data" / "classes.json"

# 出厂类别：只有一个占位类。第一次使用时在标注台「管理类别」里改成你自己的。
DEFAULT_CLASSES: list[tuple[int, str, str]] = [
    (0, "object", "默认类别：在「管理类别」里改名 / 新增 / 删除"),
]


def load_from_disk(path: Path | None = None) -> list[tuple[int, str, str]]:
    """读 `data/classes.json`；不存在或读坏了就回落到出厂类别。"""
    p = path or CLASSES_FILE
    if not p.exists():
        return list(DEFAULT_CLASSES)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"⚠️ {p} 读不出来（{e}），先用出厂类别")
        return list(DEFAULT_CLASSES)
    items = data.get("classes") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        return list(DEFAULT_CLASSES)
    out: list[tuple[int, str, str]] = []
    for it in items:
        if isinstance(it, str):
            name, desc = it, ""
        elif isinstance(it, dict):
            name = str(it.get("name") or "").strip()
            desc = str(it.get("desc") or "").strip()
        else:
            continue
        if name:
            out.append((len(out), name, desc))
    return out or list(DEFAULT_CLASSES)


def save_to_disk(names_descs: list[tuple[str, str]], path: Path | None = None) -> Path:
    """写 `data/classes.json`（原子替换）。"""
    p = path or CLASSES_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": [{"name": n, "desc": d} for n, d in names_descs],
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


CLASSES: list[tuple[int, str, str]] = load_from_disk()

NAMES: list[str] = [name for _, name, _ in CLASSES]
NUM_CLASSES: int = len(NAMES)
