#!/usr/bin/env python
"""本地「数据浏览 + 标注」小站（零额外依赖，只用标准库 + opencv）。

它是一个通用的 YOLO 标注台，不绑定任何具体业务：

  - 左列筛图（按状态 / 类别 / 主题 / 分组 / 批次 / 关键词）；
  - 中间画布画框、改框、缩放、多选、撤销重做；
  - 右列类别面板，可改名 / 新增 / 删除，并自动迁移已有标注；
  - 每张图记录「已检查 / 未检查」，方便大批量复检；
  - 预标注（规则或外部导入）以虚线显示，人工确认后变实线。

产物（每个 stem 两个文件）
--------------------------
    data/labels/<stem>.txt    YOLO：`class_id cx cy w h`（归一化）
    data/labels/<stem>.json   人读元数据：像素坐标 + origin/conf + reviewed

用法
----
    # 启动（自动开浏览器）
    python annotator/app.py --open

    # 换端口 / 不开浏览器 / 指向别的数据目录
    python annotator/app.py --port 8770 --no-browser
    python annotator/app.py --images D:\\my\\images --labels D:\\my\\labels

    # 把预标注导入工作目录（已存在的不覆盖）
    python annotator/app.py --seed

安全性：只监听 127.0.0.1，stem 必须存在于图片索引（拒绝路径穿越），只写标注目录。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import shutil
import struct
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

# Windows 控制台默认 GBK：脚本里的 ⚠️/❌ 会直接抛 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent          # annotator/
APP_ROOT = HERE.parent                           # 仓库根目录
sys.path.insert(0, str(HERE))

import classes as CLS  # noqa: E402

WEB = HERE / "web"
DATA = APP_ROOT / "data"
DEFAULT_IMAGES = DATA / "images"
DEFAULT_LABELS = DATA / "labels"
DEFAULT_PRELABEL = DATA / "prelabel"
DEFAULT_CLASSES = DATA / "classes.json"
DEFAULT_MANIFEST = DATA / "manifest.csv"
HISTORY_KEEP = 30          # 每张图保留多少个历史版本
HISTORY_MIN_GAP = 60       # 同一张图两次快照的最小间隔（秒），避免自动保存刷爆

LOW_CONF = 0.30
MIN_PRELABEL_CONF = 0.30
MAX_BODY = 8 * 1024 * 1024
MAX_UPLOAD = 32 * 1024 * 1024

# 支持的图片后缀（上传与扫描共用，避免两处口径漂移）
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MIME_BY_EXT = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".bmp": "image/bmp",
}

# ---- 类别表：进程内可变（标注台里能改），改名后立刻生效，无需重启 ----
CLASSES: list[tuple[int, str, str]] = list(CLS.CLASSES)
NAMES: list[str] = [n for _, n, _ in CLASSES]
NUM_CLASSES: int = len(NAMES)


def reload_classes(path: Path | None = None) -> None:
    """从 `data/classes.json` 重新加载（改完类别后调用；测试可传临时路径）。"""
    global CLASSES, NAMES, NUM_CLASSES
    CLASSES = list(CLS.load_from_disk(path))
    NAMES = [n for _, n, _ in CLASSES]
    NUM_CLASSES = len(NAMES)


# ---------------------------------------------------------------- 基础工具


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def imread_u(path: Path) -> np.ndarray | None:
    """支持中文路径的 imread（cv2.imread 在 Windows 上对非 ASCII 路径会失败）。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path: Path, img: np.ndarray, ext: str = ".jpg", quality: int = 82) -> bool:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


def png_size(path: Path) -> tuple[int, int]:
    """从 PNG 头读宽高（不解码整图，485 张也很快）。"""
    try:
        with path.open("rb") as f:
            head = f.read(33)
    except OSError:
        return (0, 0)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        img = imread_u(path)
        return (0, 0) if img is None else (img.shape[1], img.shape[0])
    return struct.unpack(">II", head[16:24])


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_manifest(path: Path | None = None) -> dict[str, dict]:
    """manifest.csv → {stem: {theme, page, tag}}。编码兼容 utf-8-sig / gbk。

    列名约定（都可以缺）：`file`、`theme`、`ui_page`（也接受 `page`）、`tag`。
    没有 manifest 也能用：主题 / 分组会从 sidecar JSON 或目录名推断。
    """
    path = path or DEFAULT_MANIFEST
    if not path.exists():
        return {}
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "gb18030", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return {}
    out: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(text)):
        f = (row.get("file") or "").replace("/", "\\")
        if not f:
            continue
        stem = Path(f).stem
        out[stem] = {
            "theme": (row.get("theme") or "").strip(),
            "page": (row.get("ui_page") or row.get("page") or "").strip(),
            "tag": (row.get("tag") or "").strip(),
        }
    return out


# ---------------------------------------------------------------- 标注读写


def sanitize_boxes(raw_boxes, w: int, h: int) -> tuple[list[dict], int]:
    """清洗客户端传来的框：类 id 越界丢弃、坐标夹紧、零面积丢弃。

    返回 (干净框列表, 丢弃数)。**不静默改类**：id 不认识就丢，避免把错类框存成别的类。
    """
    out: list[dict] = []
    dropped = 0
    for b in raw_boxes or []:
        if not isinstance(b, dict):
            dropped += 1
            continue
        try:
            cid = int(b.get("id", b.get("cls_id", b.get("cls"))))
        except (TypeError, ValueError):
            dropped += 1
            continue
        if not 0 <= cid < NUM_CLASSES:
            dropped += 1
            continue

        x0, y0 = safe_float(b.get("x0")), safe_float(b.get("y0"))
        x1, y1 = safe_float(b.get("x1")), safe_float(b.get("y1"))
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0

        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            dropped += 1
            continue

        origin = b.get("origin")
        if origin not in ("prelabel", "manual"):
            # 预标注 sidecar 里存的是具体方法名（nav_periodic_grid / green_hsv_blob…），
            # 有 method 就说明它是规则产出的，**不是**人工确认过的框。
            origin = "prelabel" if b.get("method") else "manual"
        conf = min(max(safe_float(b.get("conf"), 1.0), 0.0), 1.0)
        out.append({
            "cls": NAMES[cid],
            "id": cid,
            "x0": round(x0, 1), "y0": round(y0, 1),
            "x1": round(x1, 1), "y1": round(y1, 1),
            "origin": origin,
            "conf": round(conf, 2),
        })
    return out, dropped


def boxes_from_txt(path: Path, w: int, h: int) -> list[dict]:
    out: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if not 0 <= cid < NUM_CLASSES:
            continue
        x0 = (cx - bw / 2) * w
        y0 = (cy - bh / 2) * h
        out.append({
            "cls": NAMES[cid], "id": cid,
            "x0": round(x0, 1), "y0": round(y0, 1),
            "x1": round(x0 + bw * w, 1), "y1": round(y0 + bh * h, 1),
            "origin": "prelabel", "conf": 1.0,
        })
    return out


def _count_classes(boxes: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for b in boxes:
        name = b.get("cls") or NAMES[int(b["id"])]
        out[name] = out.get(name, 0) + 1
    return out


def boxes_to_txt(boxes: list[dict], w: int, h: int) -> str:
    lines = []
    for b in boxes:
        cx = (b["x0"] + b["x1"]) / 2 / w
        cy = (b["y0"] + b["y1"]) / 2 / h
        bw = (b["x1"] - b["x0"]) / w
        bh = (b["y1"] - b["y0"]) / h
        lines.append(f"{b['id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


# ---------------------------------------------------------------- 类别重映射


_NAME_OK = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fff\-]+$")


def normalize_class_payload(payload) -> list[tuple[str, str, str]]:
    """校验「整份类别表」，返回 [(name, desc, prev), …]。

    `prev` = 这一行原来是哪个类别（新增列为空）。**改名必须靠它**：
    服务端只按名字对不上就丢框，没有 prev 就分不清「改名」和「删掉旧的再加新的」。
    """
    raw = payload.get("classes") if isinstance(payload, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError("至少要有一个类别")
    if len(raw) > 60:
        raise ValueError("最多 60 个类别（YOLO 输出通道不宜过多）")
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for i, it in enumerate(raw, 1):
        if not isinstance(it, dict):
            raise ValueError(f"第 {i} 个类别格式不对")
        name = str(it.get("name") or "").strip()
        desc = str(it.get("desc") or "").strip()
        prev = str(it.get("prev") or "").strip()
        if not name:
            raise ValueError(f"第 {i} 个类别没有名字")
        if len(name) > 40:
            raise ValueError(f"类别名太长（≤40 字）：{name[:20]}…")
        if not _NAME_OK.match(name):
            raise ValueError(f"类别名只能用字母/数字/下划线/连字符/中文：{name}")
        if name.lower() in seen:
            raise ValueError(f"类别名重复：{name}")
        seen.add(name.lower())
        out.append((name, desc[:120], prev))
    return out


def migrate_label_dir(d: Path, old_names: list[str], new_names: list[str],
                      rename_map: dict[str, str] | None = None,
                      dry_run: bool = False) -> dict:
    """按**类别名**把 d 下的标注重映射到新 id 序列。

    - 名字还在（或经 `rename_map` 改过名）→ 换 id（改名/调顺序/插新类都能对齐）
    - 名字已删 → 该框丢弃（计入 dropped）
    - 只有 `.txt` 没有 `.json` → 直接重写 id 列（归一化坐标与尺寸无关）
    - `dry_run=True` → 只统计不写盘（用于「确认前先算会丢多少框」）
    """
    stats = {"files": 0, "boxes": 0, "dropped": 0, "renamed": 0}
    if not d.is_dir():
        return stats
    rmap = rename_map or {}
    new_id = {n: i for i, n in enumerate(new_names)}

    def resolve(name: str) -> str:
        """旧类名 → 新类名（改名走映射，其它原样）。"""
        if name in new_id:
            return name
        return rmap.get(name, name)

    stems = {p.stem for p in d.glob("*.txt")} | {p.stem for p in d.glob("*.json")}

    for stem in sorted(stems):
        j = d / f"{stem}.json"
        t = d / f"{stem}.txt"

        if j.exists():
            try:
                meta = json.loads(j.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                print(f"⚠️ 迁移跳过（JSON 坏了）{j.name}: {e}")
                continue
            if not isinstance(meta, dict):
                continue
            boxes, kept = [], 0
            for b in meta.get("boxes") or []:
                name = b.get("cls")
                if not name:
                    cid = int(b.get("id", -1))
                    name = old_names[cid] if 0 <= cid < len(old_names) else ""
                name = resolve(name)
                if name not in new_id:
                    stats["dropped"] += 1
                    continue
                if dry_run:
                    kept += 1
                    continue
                nb = dict(b)
                nb["id"] = new_id[name]
                nb["cls"] = name
                boxes.append(nb)
                kept += 1
            if not dry_run:
                meta["boxes"] = boxes
                write_atomic(j, json.dumps(meta, ensure_ascii=False, indent=1))
                size = meta.get("size") or [0, 0]
                w, h = int(size[0] or 0), int(size[1] or 0)
                if w and h:
                    # ⚠️ 这里**不要**过 sanitize_boxes：它会把 cls 按**旧**类名表重写一遍。
                    write_atomic(t, boxes_to_txt(boxes, w, h))
            stats["files"] += 1
            stats["boxes"] += kept
            continue

        if t.exists():
            out = []
            for line in t.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cid = int(float(parts[0]))
                except ValueError:
                    continue
                name = old_names[cid] if 0 <= cid < len(old_names) else ""
                name = resolve(name)
                if name not in new_id:
                    stats["dropped"] += 1
                    continue
                out.append(f"{new_id[name]} " + " ".join(parts[1:5]))
            if not dry_run:
                write_atomic(t, "\n".join(out) + ("\n" if out else ""))
            stats["files"] += 1
            stats["boxes"] += len(out)

    stats["renamed"] = len(rmap)
    return stats


def safe_upload_name(name: str) -> str:
    """上传文件名清洗：去路径、去怪字符、强制图片后缀。"""
    base = Path(str(name or "").replace("\\", "/")).name
    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    if ext not in IMAGE_EXTS:
        ext = ".png"
    stem = re.sub(r"[^\w\-.()\u4e00-\u9fff ]+", "_", stem).strip(" .")
    return (stem or f"upload_{int(time.time())}")[:80] + ext


def safe_batch_name(name: str) -> str:
    b = re.sub(r"[^\w\-\u4e00-\u9fff]+", "_", str(name or "")).strip("_")
    return b[:40] or "uploaded"


def _existing_dir(path: str) -> Path | None:
    """把任意路径归到一个已存在的目录：文件取父目录，不存在就向上找。"""
    if not path:
        return None
    p = Path(path).expanduser()
    if p.is_file():
        p = p.parent
    while not p.exists() and p.parent != p:
        p = p.parent
    return p if p.is_dir() else None


def list_dir(path_str: str, want_files: bool = False) -> dict:
    """给网页里的「目录浏览器」用：列子目录（classes 模式下再列 .json）。

    不依赖系统对话框，所以浏览器 / 服务跑在什么会话里都能用。
    """
    p = Path(path_str).expanduser() if path_str else Path.home()
    if p.is_file():
        p = p.parent
    if not p.exists():
        p = _existing_dir(str(p)) or Path.home()
    try:
        entries = list(p.iterdir())
    except OSError as e:
        raise ValueError(f"读取目录失败：{e}") from e

    dirs = sorted((d.name for d in entries if d.is_dir()), key=str.lower)
    files = []
    if want_files:
        files = sorted((f.name for f in entries
                        if f.is_file() and f.suffix.lower() == ".json"), key=str.lower)

    roots: list[str] = []
    if sys.platform == "win32":
        import string
        roots = [f"{c}:\\" for c in string.ascii_uppercase
                 if Path(f"{c}:\\").exists()]

    return {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else "",
        "dirs": dirs,
        "files": files,
        "roots": roots,
    }

# ---------------------------------------------------------------- 状态


class State:
    def __init__(self, labels_dir: Path, prelabel_dir: Path, raw_dir: Path,
                 thumbs_dir: Path, manifest_path: Path | None = None,
                 history_dir: Path | None = None, classes_file: Path | None = None):
        self.labels = labels_dir
        self.prelabel = prelabel_dir
        self.raw = raw_dir
        self.thumbs = thumbs_dir
        self.history = history_dir or (labels_dir.parent / ".history")
        self.classes_file = classes_file or CLS.CLASSES_FILE
        self.manifest_path = manifest_path or (raw_dir.parent / "manifest.csv")
        self.lock = threading.RLock()
        self.manifest: dict[str, dict] = {}
        self.images: dict[str, Path] = {}
        self.entries: dict[str, dict] = {}
        self.order: list[str] = []
        self.started = time.time()

    # ---- 扫描
    def scan(self) -> None:
        with self.lock:
            self.manifest = read_manifest(self.manifest_path)
            images: dict[str, Path] = {}
            for p in sorted(self.raw.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    continue
                if p.stem in images:
                    print(f"⚠️ 图片重名，后出现的覆盖前面的: {p}")
                images[p.stem] = p
            self.images = images
            self.order = sorted(images, key=lambda s: (images[s].parent.name, s))
            self.entries = {}
            for stem in self.order:
                self.entries[stem] = self._build_entry(stem)

    def _insert(self, stem: str, path: Path) -> dict:
        """把新图并进索引（不重扫全部 —— 一次上传几十张不该 O(n²)）。"""
        with self.lock:
            self.images[stem] = path
            self.order = sorted(self.images, key=lambda s: (self.images[s].parent.name, s))
            entry = self._build_entry(stem)
            self.entries[stem] = entry
            return dict(entry)

    def set_dirs(self, images_dir: Path, labels_dir: Path,
                 prelabel_dir: Path | None = None) -> dict:
        """运行时切换输入 / 输出目录（不移动任何文件）。

        - 输入目录必须已存在（只读扫描）；
        - 输出目录不存在会自动创建；
        - 缩略图 / 历史跟着输出目录走（放在它的同级 `.thumbs` / `.history`）。
        """
        images_dir = images_dir.expanduser().resolve()
        labels_dir = labels_dir.expanduser().resolve()
        if not images_dir.is_dir():
            raise ValueError(f"图片目录不存在：{images_dir}")
        labels_dir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.raw = images_dir
            self.labels = labels_dir
            if prelabel_dir is not None:
                self.prelabel = prelabel_dir.expanduser().resolve()
            self.thumbs = labels_dir.parent / ".thumbs"
            self.history = labels_dir.parent / ".history"
            self.manifest_path = images_dir.parent / "manifest.csv"
            self.images = {}
            self.entries = {}
            self.order = []
        self.scan()
        return {
            "images": str(self.raw), "labels": str(self.labels),
            "prelabel": str(self.prelabel), "count": len(self.order),
        }

    # ---- 上传（通用数据集入口）
    def add_image(self, data: bytes, name: str, batch: str) -> dict:
        if len(data) > MAX_UPLOAD:
            raise ValueError("单张图不能超过 32MB")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("不是能识别的图片（支持 png / jpg / webp / bmp）")

        batch_dir = self.raw / safe_batch_name(batch)
        batch_dir.mkdir(parents=True, exist_ok=True)
        fname = safe_upload_name(name)
        stem, ext = Path(fname).stem, Path(fname).suffix
        with self.lock:
            taken = set(self.images)
            base, k = stem, 2
            while stem in taken:
                stem = f"{base}_{k}"
                k += 1
        dst = batch_dir / f"{stem}{ext}"
        dst.write_bytes(data)
        entry = self._insert(stem, dst)
        return {
            "stem": stem, "name": dst.name, "batch": batch_dir.name,
            "w": entry["w"], "h": entry["h"], "rel": entry["rel"],
        }

    # ---- 类别管理（含按名字重映射全部标注）
    def replace_classes(self, payload) -> dict:
        items = normalize_class_payload(payload)
        old_names = list(NAMES)
        new_names = [n for n, _, _ in items]
        rename_map = {}
        for name, _desc, prev in items:
            if prev and prev != name:
                rename_map.setdefault(prev, name)
        # 同一行既没改名、名字序列也没变 → 只更新说明，不碰任何标注
        if new_names == old_names and not rename_map:
            CLS.save_to_disk([(n, d) for n, d, _ in items], self.classes_file)
            reload_classes(self.classes_file)
            self.scan()
            return {"classes": self.class_list(), "migrated": None, "backup": ""}

        # ⚠️ 防误删：先空跑一遍算会丢多少框，任何会丢框的提交都必须显式 allow_drop。
        # 两种来源：① 删掉的类别名下还有框；② 改名时 prev 对不上旧名字（客户端 bug）。
        if not payload.get("allow_drop"):
            preview = migrate_label_dir(self.labels, old_names, new_names, rename_map,
                                        dry_run=True)
            if preview["dropped"]:
                hint = ("类别数没减少 —— 多半是改名时 prev 没对上原来的名字"
                        if len(new_names) >= len(old_names)
                        else "被删掉的类别名下还有标注")
                raise ValueError(
                    f"这次提交会丢弃 {preview['dropped']} 个框（{hint}）。"
                    "已中止，标注没有被改动；确认要删请带 allow_drop=true。"
                )

        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_root = self.history / f"_classes-{ts}"
        backup_note = ""
        for d in (self.labels, self.prelabel):
            if not d.is_dir():
                continue
            try:
                count = len(list(d.glob("*.*")))
            except OSError:
                count = 0
            if not count:
                continue
            dst = backup_root / d.name
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(d, dst)
                backup_note = str(backup_root)
            except OSError as e:
                print(f"⚠️ 类别迁移备份失败（继续迁移）{d}: {e}")

        stats = {
            "labels": migrate_label_dir(self.labels, old_names, new_names, rename_map),
            "prelabel": migrate_label_dir(self.prelabel, old_names, new_names, rename_map),
            "renamed": rename_map,
        }

        CLS.save_to_disk([(n, d) for n, d, _ in items], self.classes_file)
        reload_classes(self.classes_file)
        self.thumbs.mkdir(parents=True, exist_ok=True)
        for f in self.thumbs.glob("*.jpg"):
            try:
                f.unlink()          # 尺寸没变，但为避免「图还在、框错位」的错觉，清掉缓存
            except OSError:
                pass
        self.scan()
        return {"classes": self.class_list(), "migrated": stats, "backup": backup_note}

    def class_list(self) -> list[dict]:
        return [{"id": cid, "name": name, "desc": desc} for cid, name, desc in CLASSES]

    def _build_entry(self, stem: str) -> dict:
        src = self.images[stem]
        w, h = png_size(src)
        side = self._read_sidecar(stem)
        if side and side.get("size"):
            sw, sh = int(side["size"][0] or 0), int(side["size"][1] or 0)
            if sw and sh:
                w, h = sw, sh

        guessed = self._guess_meta(stem, src)
        boxes = side.get("boxes") if side else []
        if boxes is None:
            boxes = []
        if not side:
            txt = self.labels / f"{stem}.txt"
            if txt.exists() and w and h:
                boxes = boxes_from_txt(txt, w, h)

        boxes = sanitize_boxes(boxes, w, h)[0] if (w and h) else []
        has_label = (self.labels / f"{stem}.txt").exists()
        cls_counts: dict[str, int] = {}
        for b in boxes:
            cls_counts[b["cls"]] = cls_counts.get(b["cls"], 0) + 1
        try:
            rel = src.relative_to(APP_ROOT).as_posix()
        except ValueError:
            rel = src.as_posix()
        return {
            "stem": stem,
            "name": src.name,
            "rel": rel,
            "tag": guessed["tag"],
            "theme": guessed["theme"],
            "page": guessed["page"],
            "w": w, "h": h,
            "boxes": len(boxes),
            "low": sum(1 for b in boxes if b["conf"] < LOW_CONF),
            "pending": sum(1 for b in boxes if b["origin"] == "prelabel"),
            "manual": sum(1 for b in boxes if b["origin"] == "manual"),
            "cls_ids": sorted({b["id"] for b in boxes}),
            "cls_counts": cls_counts,
            "has_label": has_label,
            "reviewed": bool(side.get("reviewed")) if side else False,
            "updated_at": (side or {}).get("updated_at", ""),
            "mtime": int(src.stat().st_mtime),
        }

    def _read_sidecar(self, stem: str) -> dict | None:
        for d in (self.labels, self.prelabel):
            p = d / f"{stem}.json"
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                print(f"⚠️ 读取 {p.name} 失败: {e}")
                continue
            if isinstance(data, dict):
                data["_from"] = "labels" if d == self.labels else "prelabel"
                return data
        return None

    def _guess_meta(self, stem: str, src: Path) -> dict:
        """主题 / 分组 / 批次：manifest 优先，其次 sidecar，最后目录名。

        不预设任何业务枚举，值是什么就原样显示（前端按实际取值生成筛选项）。
        """
        m = self.manifest.get(stem, {})
        side = self._read_sidecar(stem) or {}
        page = m.get("page") or side.get("page") or "unknown"
        tag = m.get("tag") or side.get("tag") or src.parent.name
        theme = m.get("theme") or side.get("theme") or "unknown"
        return {"page": page, "tag": tag, "theme": theme}

    # ---- 读取 / 保存
    def get_entry(self, stem: str) -> dict | None:
        with self.lock:
            return dict(self.entries[stem]) if stem in self.entries else None

    def load_label(self, stem: str) -> dict | None:
        with self.lock:
            entry = self.entries.get(stem)
            if not entry:
                return None
            side = self._read_sidecar(stem) or {}
            boxes = side.get("boxes") or []
            if not boxes:
                txt = self.labels / f"{stem}.txt"
                if txt.exists() and not side:
                    boxes = boxes_from_txt(txt, entry["w"], entry["h"])
            boxes, _ = sanitize_boxes(boxes, entry["w"], entry["h"])
            return {
                **entry,
                "boxes": boxes,
                "reviewed": bool(side.get("reviewed")),
                "note": side.get("note", ""),
                "from": side.get("_from", ""),
            }

    def save_label(self, stem: str, payload: dict) -> dict:
        with self.lock:
            entry = self.entries.get(stem)
            if not entry:
                raise KeyError(stem)
            w, h = entry["w"], entry["h"]
            if not w or not h:
                raise ValueError("图片尺寸未知，无法保存")

            boxes, dropped = sanitize_boxes(payload.get("boxes", []), w, h)
            kept_boxes = []
            for box in boxes:
                if box.get("origin") == "prelabel" and float(box.get("conf", 1.0)) < MIN_PRELABEL_CONF:
                    dropped += 1
                    continue
                kept_boxes.append(box)
            boxes = kept_boxes

            old = self._read_sidecar(stem) or {}
            reviewed = payload.get("reviewed", old.get("reviewed", False))
            note = payload.get("note", old.get("note", ""))

            self._snapshot_history(stem)

            self.labels.mkdir(parents=True, exist_ok=True)
            write_atomic(self.labels / f"{stem}.txt", boxes_to_txt(boxes, w, h))
            meta = {
                "image": entry["rel"],
                "size": [w, h],
                "theme": entry["theme"],
                "page": entry["page"],
                "tag": entry["tag"],
                "reviewed": bool(reviewed),
                "reviewed_at": now_text() if reviewed else "",
                "updated_at": now_text(),
                "boxes": boxes,
                "note": note,
            }
            write_atomic(
                self.labels / f"{stem}.json",
                json.dumps(meta, ensure_ascii=False, indent=1),
            )

            entry.update({
                "boxes": len(boxes),
                "low": sum(1 for b in boxes if b["conf"] < LOW_CONF),
                "pending": sum(1 for b in boxes if b["origin"] == "prelabel"),
                "manual": sum(1 for b in boxes if b["origin"] == "manual"),
                "cls_ids": sorted({b["id"] for b in boxes}),
                "cls_counts": _count_classes(boxes),
                "has_label": True,
                "reviewed": bool(reviewed),
                "updated_at": meta["updated_at"],
            })
            self.entries[stem] = entry
            return {**entry, "box_list": boxes, "reviewed": bool(reviewed),
                    "note": note, "dropped": dropped, "from": "labels"}

    # ---- 历史版本（每次保存前给旧内容留一份，最多 30 份 / 每分钟 1 份）
    def _history_dir(self, stem: str) -> Path:
        return self.history / stem

    def _snapshot_history(self, stem: str) -> None:
        src = self.labels / f"{stem}.json"
        if not src.exists():
            return
        d = self._history_dir(stem)
        d.mkdir(parents=True, exist_ok=True)
        try:
            files = sorted(d.glob("*.json"))
            if files and time.time() - files[-1].stat().st_mtime < HISTORY_MIN_GAP:
                return
        except OSError:
            pass

        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = d / f"{ts}.json"
        if dst.exists():
            dst = d / f"{ts}-{int(time.time() * 1000) % 1000:03d}.json"
        try:
            shutil.copy2(src, dst)
        except OSError as e:
            print(f"⚠️ 历史快照失败 {stem}: {e}")
            return

        files = sorted(d.glob("*.json"))
        for f in files[:-HISTORY_KEEP]:
            try:
                f.unlink()
            except OSError:
                pass

    def list_history(self, stem: str) -> list[dict]:
        d = self._history_dir(stem)
        if not d.is_dir():
            return []
        items = []
        for f in sorted(d.glob("*.json")):
            try:
                meta = json.loads(f.read_text(encoding="utf-8"))
                mtime = f.stat().st_mtime
            except (OSError, json.JSONDecodeError):
                continue
            boxes = meta.get("boxes") or []
            items.append({
                "name": f.name,
                "ts": datetime.fromtimestamp(mtime).strftime("%m-%d %H:%M:%S"),
                "boxes": len(boxes),
                "pending": sum(1 for b in boxes if b.get("origin") != "manual" and b.get("method")),
                "reviewed": bool(meta.get("reviewed")),
            })
        return list(reversed(items))

    def restore_history(self, stem: str, name: str) -> dict:
        if not name or Path(name).name != name or not name.endswith(".json"):
            raise ValueError("历史版本名不合法")
        p = self._history_dir(stem) / name
        if not p.exists():
            raise ValueError("找不到这个历史版本")
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"历史版本损坏: {e}") from e
        return self.save_label(stem, {
            "boxes": meta.get("boxes") or [],
            "reviewed": bool(meta.get("reviewed")),
            "note": meta.get("note", ""),
        })

    # ---- 缩略图
    def thumb_path(self, stem: str) -> Path:
        return self.thumbs / f"{stem}.jpg"

    def ensure_thumb(self, stem: str) -> Path | None:
        src = self.images.get(stem)
        if src is None:
            return None
        dst = self.thumb_path(stem)
        try:
            if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
                return dst
        except OSError:
            pass

        img = imread_u(src)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w > 420:
            img = cv2.resize(img, (420, max(1, round(h * 420 / w))), interpolation=cv2.INTER_AREA)
        self.thumbs.mkdir(parents=True, exist_ok=True)
        return dst if imwrite_u(dst, img) else None

    # ---- 汇总
    def stats(self) -> dict:
        with self.lock:
            entries = list(self.entries.values())
            per_class = {name: {"boxes": 0, "images": 0} for name in NAMES}
            for e in entries:
                counts = e.get("cls_counts") or {}
                for name, n in counts.items():
                    if name in per_class:
                        per_class[name]["boxes"] += n
                        per_class[name]["images"] += 1

            by_theme: dict[str, int] = {}
            by_page: dict[str, int] = {}
            by_tag: dict[str, int] = {}
            for e in entries:
                by_theme[e["theme"]] = by_theme.get(e["theme"], 0) + 1
                by_page[e["page"]] = by_page.get(e["page"], 0) + 1
                by_tag[e["tag"]] = by_tag.get(e["tag"], 0) + 1

            return {
                "images": len(entries),
                "boxes": sum(e["boxes"] for e in entries),
                "reviewed": sum(1 for e in entries if e["reviewed"]),
                "labeled": sum(1 for e in entries if e["has_label"]),
                "empty": sum(1 for e in entries if e["has_label"] and not e["boxes"]),
                "low_conf": sum(e["low"] for e in entries),
                "per_class": per_class,
                "by_theme": by_theme,
                "by_page": by_page,
                "by_tag": dict(sorted(by_tag.items())),
                "presets": {
                    "low_conf_threshold": LOW_CONF,
                },
            }

    def listing(self) -> dict:
        with self.lock:
            return {
                "images": [dict(e) for e in self.entries.values()],
                "stats": self.stats(),
                "classes": [
                    {"id": cid, "name": name, "desc": desc} for cid, name, desc in CLASSES
                ],
                "labels_dir": str(self.labels),
                "raw_dir": str(self.raw),
                "low_conf_threshold": LOW_CONF,
            }


# ---------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "YoloAnnotator/1.0"
    sys_version = ""

    @property
    def state(self) -> State:
        return self.server.state  # type: ignore[attr-defined]

    # ---- 基础响应
    def log_message(self, fmt: str, *args) -> None:
        # 缩略图请求太吵，只在出错时打
        if args and str(args[0]).startswith("GET /thumb/"):
            return
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def send_bytes(self, data: bytes, ctype: str, status: int = 200,
                   cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, obj, status: int = 200) -> None:
        self.send_bytes(
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
            cache="no-store",
        )

    def send_text(self, text: str, status: int = 200) -> None:
        self.send_bytes(text.encode("utf-8"), "text/plain; charset=utf-8", status,
                        cache="no-store")

    # ---- GET
    def do_GET(self) -> None:  # noqa: N802
        try:
            self.route_get()
        except Exception as e:  # noqa: BLE001
            self.send_text(f"500 {type(e).__name__}: {e}", 500)
            print(f"❌ GET {self.path} -> {type(e).__name__}: {e}")

    def route_get(self) -> None:
        url = urlparse(self.path)
        path = unquote(url.path)

        if path in ("/", "/index.html"):
            return self.serve_web("index.html", "text/html; charset=utf-8")
        if path == "/app.js":
            return self.serve_web("app.js", "text/javascript; charset=utf-8")
        if path == "/app.css":
            return self.serve_web("app.css", "text/css; charset=utf-8")

        if path == "/api/meta":
            return self.send_json({
                "classes": self.state.class_list(),
                "labels_dir": str(self.state.labels),
                "raw_dir": str(self.state.raw),
                "prelabel_dir": str(self.state.prelabel),
                "classes_file": str(self.state.classes_file),
                "low_conf_threshold": LOW_CONF,
                "thumb_max_w": 420,
            })
        if path == "/api/ls":
            q = parse_qs(url.query)
            kind = (q.get("kind") or ["images"])[0]
            p = (q.get("path") or [""])[0]
            try:
                return self.send_json(list_dir(p, want_files=(kind == "classes")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if path == "/api/classes":
            return self.send_json({"classes": self.state.class_list()})
        if path == "/api/images":
            return self.send_json(self.state.listing())
        if path == "/api/stats":
            return self.send_json(self.state.stats())

        if path.startswith("/api/label/"):
            stem = path[len("/api/label/"):]
            data = self.state.load_label(stem)
            if data is None:
                return self.send_json({"error": "找不到这张图"}, 404)
            return self.send_json(data)

        if path.startswith("/api/history/"):
            stem = path[len("/api/history/"):]
            if stem not in self.state.images:
                return self.send_json({"error": "找不到这张图"}, 404)
            return self.send_json({"items": self.state.list_history(stem)})

        if path.startswith("/img/"):
            stem = path[len("/img/"):]
            src = self.state.images.get(stem)
            if src is None:
                return self.send_text("404 找不到图片", 404)
            mime = MIME_BY_EXT.get(src.suffix.lower(), "application/octet-stream")
            return self.send_bytes(src.read_bytes(), mime, cache="no-store")

        if path.startswith("/thumb/"):
            stem = path[len("/thumb/"):]
            dst = self.state.ensure_thumb(stem)
            if dst is None:
                return self.send_text("404 缩略图不可用", 404)
            return self.send_bytes(dst.read_bytes(), "image/jpeg", cache="public, max-age=86400")

        if path in ("/favicon.ico", "/favicon.svg", "/apple-touch-icon.png", "/icon-256.png"):
            name = path.lstrip("/")
            ctype = {
                ".ico": "image/x-icon", ".svg": "image/svg+xml", ".png": "image/png",
            }[Path(name).suffix]
            return self.serve_web(name, ctype, cache="public, max-age=86400")

        return self.send_text("404", 404)

    def serve_web(self, name: str, ctype: str, cache: str = "no-cache") -> None:
        p = WEB / name
        if not p.exists():
            return self.send_text(f"缺少前端文件: {p}", 500)
        self.send_bytes(p.read_bytes(), ctype, cache=cache)

    # ---- POST
    def do_POST(self) -> None:  # noqa: N802
        try:
            self.route_post()
        except Exception as e:  # noqa: BLE001
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
            print(f"❌ POST {self.path} -> {type(e).__name__}: {e}")

    def route_post(self) -> None:
        url = urlparse(self.path)
        path = unquote(url.path)

        if path == "/api/reload":
            reload_classes(self.state.classes_file)
            self.state.scan()
            return self.send_json({"ok": True, "images": len(self.state.order)})

        if path == "/api/dirs":
            payload = self.read_json()
            if payload is None:
                return
            images = str(payload.get("images") or "").strip()
            labels = str(payload.get("labels") or "").strip()
            prelabel = str(payload.get("prelabel") or "").strip()
            classes = str(payload.get("classes") or "").strip()
            if not images or not labels:
                return self.send_json({"error": "输入目录和输出目录都不能为空"}, 400)
            try:
                warning = ""
                if classes:
                    cf = Path(classes)
                    if cf.exists():
                        reload_classes(cf)
                    else:
                        # 路径不存在就按当前类别建一份，别让「切换文件夹」被一个
                        # 还没保存过的 classes.json 挡住。
                        try:
                            CLS.save_to_disk(
                                [(n, d) for _, n, d in CLASSES], cf)
                            warning = f"已创建类别文件：{cf}"
                        except OSError as e:
                            warning = f"类别文件创建失败，沿用当前类别：{e}"
                    self.state.classes_file = cf
                info = self.state.set_dirs(
                    Path(images), Path(labels), Path(prelabel) if prelabel else None)
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except OSError as e:
                return self.send_json({"error": f"读取目录失败: {e}"}, 500)
            return self.send_json({"ok": True, "warning": warning, **info})

        if path == "/api/seed":
            payload = self.read_json()
            if payload is None:
                return
            try:
                if payload.get("sync"):
                    copied, skipped = sync_prelabels(self.state)
                else:
                    copied = seed_labels(self.state, bool(payload.get("overwrite")))
                    skipped = 0
            except OSError as e:
                return self.send_json({"error": f"导入失败: {e}"}, 500)
            # prelabel.py 可能刚创建 / 更新了 classes.json：以磁盘为准重新加载
            reload_classes(self.state.classes_file)
            self.state.scan()
            labeled = sum(1 for e in self.state.entries.values() if e["has_label"])
            return self.send_json({
                "ok": True, "copied": copied, "skipped": skipped,
                "images": len(self.state.order), "labeled": labeled,
            })

        if path == "/api/upload":
            return self.handle_upload(url.query)

        if path == "/api/classes":
            payload = self.read_json()
            if payload is None:
                return
            try:
                result = self.state.replace_classes(payload)
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except OSError as e:
                return self.send_json({"error": f"写盘失败: {e}"}, 500)
            return self.send_json(result)

        if path.startswith("/api/label/"):
            stem = path[len("/api/label/"):]
            if stem not in self.state.images:
                return self.send_json({"error": "找不到这张图"}, 404)
            payload = self.read_json()
            if payload is None:
                return
            try:
                saved = self.state.save_label(stem, payload)
            except (KeyError, ValueError) as e:
                return self.send_json({"error": str(e)}, 400)
            except OSError as e:
                return self.send_json({"error": f"写盘失败: {e}"}, 500)
            return self.send_json(saved)

        if path.startswith("/api/history/"):
            stem = path[len("/api/history/"):]
            if stem not in self.state.images:
                return self.send_json({"error": "找不到这张图"}, 404)
            payload = self.read_json()
            if payload is None:
                return
            try:
                saved = self.state.restore_history(stem, str(payload.get("name") or ""))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except OSError as e:
                return self.send_json({"error": f"写盘失败: {e}"}, 500)
            return self.send_json(saved)

        return self.send_json({"error": "404"}, 404)

    def handle_upload(self, query: str) -> None:
        """上传一张图：`POST /api/upload?batch=<批次>&name=<文件名>`，body 是原始字节。

        走原始字节而不是 multipart：前端可以直接把 File 当 body 发，省掉一套
        边界解析（也就不用引入第三方库）。
        """
        q = parse_qs(query)
        name = (q.get("name") or [""])[0]
        batch = (q.get("batch") or ["uploaded"])[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self.send_json({"error": "请求体为空"}, 400)
        if length > MAX_UPLOAD:
            return self.send_json({"error": "单张图不能超过 32MB"}, 413)
        data = self.rfile.read(length)
        try:
            saved = self.state.add_image(data, name, batch)
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        except OSError as e:
            return self.send_json({"error": f"写盘失败: {e}"}, 500)
        return self.send_json(saved)

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self.send_json({"error": "请求体为空"}, 400)
            return None
        if length > MAX_BODY:
            self.send_json({"error": "请求体过大"}, 413)
            return None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            self.send_json({"error": f"JSON 解析失败: {e}"}, 400)
            return None
        if not isinstance(data, dict):
            self.send_json({"error": "请求体必须是对象"}, 400)
            return None
        return data


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, state: State):
        super().__init__(addr, handler)
        self.state = state


# ---------------------------------------------------------------- 导入预标注


def seed_labels(state: State, overwrite: bool) -> int:
    src = state.prelabel
    if not src.is_dir():
        print(f"❌ 找不到预标注目录: {src}")
        return 0
    state.labels.mkdir(parents=True, exist_ok=True)
    copied = 0
    for txt in sorted(src.glob("*.txt")):
        stem = txt.stem
        dst_txt = state.labels / txt.name
        dst_json = state.labels / f"{stem}.json"
        if dst_txt.exists() and not overwrite:
            continue
        shutil.copy2(txt, dst_txt)
        j = src / f"{stem}.json"
        if j.exists():
            try:
                meta = json.loads(j.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
            # 把绝对路径改成相对路径，方便进 git / 换机器
            img = state.images.get(stem)
            if img is not None:
                try:
                    meta["image"] = img.relative_to(APP_ROOT).as_posix()
                except ValueError:
                    meta["image"] = img.as_posix()
            meta.setdefault("reviewed", False)
            dst_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        copied += 1
    return copied


def sync_prelabels(state: State, keep_manual: bool = True) -> tuple[int, int]:
    """用最新预标注覆盖**没动过**的图，返回 (覆盖数, 跳过数)。

    用途：规则预标注口径变了之后，把大批图重新刷一遍，
    但**绝不能**覆盖用户已经手工修过的那几张。

    跳过条件（任一命中）：
    - `reviewed: true` —— 用户按过「已检查」；
    - **含 `origin == "manual"` 的框** —— 用户手工画过 / 改过 / 确认过。
      ⚠️ 只看 `reviewed` 是不够的：用户经常一张图改半小时却忘了按「已检查」，
      旧实现会把这一张整份覆盖掉（2026-10-30 差点把正在标的那张冲掉）。

    覆盖前会把旧文件备份到 `data/.history/_prelabel-sync-<ts>/`（该目录不进 git），
    所以「重新预框」本身也可回退。
    """
    src = state.prelabel
    if not src.is_dir():
        print(f"❌ 找不到预标注目录: {src}")
        return (0, 0)
    state.labels.mkdir(parents=True, exist_ok=True)
    backup = state.history / f"_prelabel-sync-{datetime.now():%Y%m%d-%H%M%S}"
    copied = skipped = 0
    for txt in sorted(src.glob("*.txt")):
        stem = txt.stem
        dst_json = state.labels / f"{stem}.json"
        reviewed = manual = False
        if dst_json.exists():
            try:
                old = json.loads(dst_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                old = {}
            reviewed = bool(old.get("reviewed"))
            manual = any(b.get("origin") == "manual" for b in old.get("boxes") or [])
        if reviewed or (keep_manual and manual):
            skipped += 1
            continue

        # 备份旧的两份文件（有才备份）
        for old_path in (state.labels / txt.name, dst_json):
            if old_path.exists():
                backup.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old_path, backup / old_path.name)

        shutil.copy2(txt, state.labels / txt.name)
        j = src / f"{stem}.json"
        if j.exists():
            try:
                meta = json.loads(j.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
            img = state.images.get(stem)
            if img is not None:
                try:
                    meta["image"] = img.relative_to(APP_ROOT).as_posix()
                except ValueError:
                    meta["image"] = img.as_posix()
            meta["reviewed"] = False
            dst_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        copied += 1
    if copied:
        try:
            shown = backup.relative_to(APP_ROOT)
        except ValueError:
            shown = backup
        print(f"  （被覆盖的旧标注已备份到 {shown}）")
    return (copied, skipped)


# ---------------------------------------------------------------- 入口


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO 标注台：本地数据浏览 + 标注")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--labels", default=str(DEFAULT_LABELS),
                    help="标注读写目录（默认 data/labels）")
    ap.add_argument("--images", "--raw", dest="images", default=str(DEFAULT_IMAGES),
                    help="图片目录（默认 data/images）")
    ap.add_argument("--prelabel", default=str(DEFAULT_PRELABEL),
                    help="预标注来源（--seed 用，默认 data/prelabel）")
    ap.add_argument("--classes", default=str(DEFAULT_CLASSES),
                    help="类别定义 JSON（默认 data/classes.json）")
    ap.add_argument("--seed", action="store_true", help="把预标注导入标注目录（已存在的跳过）")
    ap.add_argument("--seed-overwrite", action="store_true", help="导入并覆盖已有标注")
    ap.add_argument("--sync-prelabel", action="store_true",
                    help="用最新预标注覆盖**未检查过**的图（已检查的不动）")
    ap.add_argument("--seed-only", action="store_true", help="只导入/同步，不启动服务")
    ap.add_argument("--open", dest="open_browser", action="store_true", help="启动后打开浏览器")
    ap.add_argument("--no-browser", dest="open_browser", action="store_false")
    ap.set_defaults(open_browser=False)
    args = ap.parse_args()

    if not WEB.is_dir():
        print(f"❌ 缺少前端目录: {WEB}")
        return 1

    labels_dir = Path(args.labels)
    images_dir = Path(args.images)
    classes_file = Path(args.classes)
    reload_classes(classes_file)
    # 首次启动就把类别文件落盘：否则「文件夹」里默认填的路径是个不存在的文件
    if not classes_file.exists():
        try:
            CLS.save_to_disk([(n, d) for _, n, d in CLASSES], classes_file)
            print(f"已创建类别文件：{classes_file}")
        except OSError as e:
            print(f"⚠️ 类别文件创建失败（不影响本次运行）：{e}")

    state = State(
        labels_dir=labels_dir,
        prelabel_dir=Path(args.prelabel),
        raw_dir=images_dir,
        thumbs_dir=labels_dir.parent / ".thumbs",
        history_dir=labels_dir.parent / ".history",
        classes_file=classes_file,
        manifest_path=images_dir.parent / "manifest.csv",
    )
    state.scan()
    if not state.order:
        print(f"⚠️ {state.raw} 下还没有图片 —— 起服务后点顶栏「＋ 图片」上传即可")

    if args.seed or args.seed_overwrite:
        n = seed_labels(state, overwrite=args.seed_overwrite)
        print(f"✅ 导入预标注 {n} 个 → {state.labels}")
        state.scan()

    if args.sync_prelabel:
        copied, skipped = sync_prelabels(state)
        print(f"✅ 同步预标注 {copied} 个（跳过 {skipped} 个：已检查或有手工框）→ {state.labels}")
        state.scan()

    if args.seed_only and (args.seed or args.seed_overwrite or args.sync_prelabel):
        labeled = sum(1 for e in state.entries.values() if e["has_label"])
        reviewed = sum(1 for e in state.entries.values() if e["reviewed"])
        print(f"   现在有 {labeled} / {len(state.order)} 张带标注，其中已检查 {reviewed} 张")
        return 0

    labeled = sum(1 for e in state.entries.values() if e["has_label"])
    print("=" * 66)
    print(f"标注台: http://{args.host}:{args.port}/")
    print(f"  图片  : {len(state.order)} 张（{state.raw}）")
    print(f"  标注  : {labeled} 个（{state.labels}）")
    if labeled < len(state.order):
        print(f"  未导入: {len(state.order) - labeled} 张 —— 可加 --seed 从预标注导入")
    print(f"  缩略图: {state.thumbs}")
    print("  停止  : Ctrl+C")
    print("=" * 66)

    try:
        httpd = Server((args.host, args.port), Handler, state)
    except OSError as e:
        print(f"❌ 端口 {args.port} 绑定失败: {e}")
        print("   → 换端口: --port 8770")
        return 1

    if args.open_browser:
        open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        threading.Timer(0.9, lambda: webbrowser.open(f"http://{open_host}:{args.port}/")).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
