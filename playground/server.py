"""YOLO 试炼场 —— 上传一张图，模型现场标注，看 bbox 到底准不准。

它刻意做成**模型无关**、**项目无关**：
    # 自动发现 `runs/*/weights/best.pt`（也支持 Ultralytics 的 runs/detect/*/weights）
    # 上传任意图片（PNG/JPG/WebP），长边超限自动压缩
    # 文件名能对上 `data/labels/*.json` 时，一并返回人工标注（真值）做对照
    # 前端自己画框（可逐类开关、可悬停高亮），不依赖后端渲染图

为什么不用 FastAPI
------------------
一个「上传 + 推理 + 返回 JSON」的页面，标准库 `http.server` 足够，
少一个依赖就少一处装不上的风险（只需要 opencv / ultralytics）。

用法
----
    # 自动发现项目里的 runs/*/weights/best.pt
    python playground/server.py --port 8792

    # 指定权重（可多个，页面上切换）
    python playground/server.py --weights a.pt,b.pt --port 8792

    # 没有 GPU 时
    python playground/server.py --device cpu

接口
----
    GET  /api/meta                 → 权重列表 + 类别 + 预设 + 限制 + 示例图
    GET  /api/samples              → 示例图清单（原图尺寸 + 标注框数）
    GET  /api/sample/<stem>        → 示例原图
    POST /api/annotate?model=&conf=&preset=&name=&gt=auto
                                   body=图片原始字节
                                   → {ok, ms, width, height, image, boxes[], gt?}
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

# Windows 控制台默认 GBK：脚本里的 ⚠️/❌ 会直接抛 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent        # playground/
APP_ROOT = ROOT.parent                         # 仓库根目录
WEB = ROOT / "web"
DEFAULT_RUNS = APP_ROOT / "runs"
DEFAULT_LABELS = APP_ROOT / "data" / "labels"
DEFAULT_IMAGES = APP_ROOT / "data" / "images"
DEFAULT_CLASSES = APP_ROOT / "data" / "classes.json"
DEFAULT_SAMPLES = APP_ROOT / "samples"

MAX_BODY = 8 * 1024 * 1024        # 上传上限 8MB（压缩后一般 <300KB）
MAX_SIDE = 1600                   # 长边上限，超过自动压缩（和页面说明一致）
DEFAULT_IMGSZ = 960
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# 类别配色（按类名固定，跨图一致；超出部分循环）
PALETTE = [
    (52, 152, 219), (46, 204, 113), (231, 76, 60), (241, 196, 15),
    (155, 89, 182), (26, 188, 156), (230, 126, 34), (52, 73, 94),
    (211, 84, 0), (39, 174, 96), (142, 68, 173), (41, 128, 185),
    (0, 122, 255), (255, 99, 71), (127, 255, 0), (255, 0, 255),
    (0, 255, 255), (255, 165, 0),
]


# ---------------------------------------------------------------- 权重发现

def _training_cmds() -> list[str]:
    """当前真在跑的 `train.py` 命令行（拿不到 psutil 就返回空，走文件时间兜底）。

    为什么不用「results.csv 很久没更新」当唯一判据：提前停止（early stop）时
    行数到不了总 epoch，而训练刚结束的那几分钟文件又还是「刚写过」，
    两件事叠在一起会把**已经跑完**的权重标成「训练中」（实测踩过）。
    进程命令行是最直接的证据：命令行里带着 run 名字就是在跑这个 run。
    """
    try:
        import psutil
    except ImportError:
        return []
    found: list[str] = []
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            parts = proc.info.get("cmdline") or []
        except Exception:
            continue
        if not parts:
            continue
        exe = (proc.info.get("name") or "").lower()
        if "python" not in exe:          # powershell 包装壳的命令行里也会有 "train.py"
            continue
        if "-c" in parts[1:]:            # `python -c "...train.py..."` 不是真在训练
            continue
        if any(str(a).endswith("train.py") for a in parts[1:]):
            found.append(" ".join(str(a) for a in parts))
    return found


def _run_progress(best: Path) -> dict:
    """读 run 的真实进度：`args.yaml` 里的总 epoch + `results.csv` 的行数。

    为什么不用「文件 mtime 很新」判训练中：实测（2026-10-31）训练被别的进程拖慢后
    一个 epoch 要十几分钟，`results.csv` 长时间不动，按时间窗会把**正在训练**的
    run 误判成「已训完」并抢走默认权重 —— 而这个 `best.pt` 还在被覆写，
    加载它既慢又可能拿到半成品。行数 vs 总 epoch 是确定性的。
    """
    run = best.parent.parent
    info: dict = {"done": 0, "total": None, "map50": None, "map5095": None,
                  "updated": best.stat().st_mtime}

    args_yaml = run / "args.yaml"
    if args_yaml.is_file():
        for line in args_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("epochs:"):
                try:
                    info["total"] = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
                break

    results = run / "results.csv"
    if results.is_file():
        info["updated"] = max(info["updated"], results.stat().st_mtime)
        try:
            with results.open(encoding="utf-8", errors="ignore", newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) >= 2:
                header = [h.strip() for h in rows[0]]
                info["done"] = len(rows) - 1
                last = rows[-1]
                for key, field in (("metrics/mAP50(B)", "map50"),
                                   ("metrics/mAP50-95(B)", "map5095")):
                    if key in header and header.index(key) < len(last):
                        info[field] = round(float(last[header.index(key)]), 4)
        except (ValueError, OSError):
            pass
    return info


def _run_in_training(best: Path, window: float = 900.0) -> bool:
    """兜底判据（`args.yaml` / `results.csv` 缺失时）：近期有没有被写过。"""
    marks = [best.stat().st_mtime]
    results = best.parent.parent / "results.csv"
    if results.is_file():
        marks.append(results.stat().st_mtime)
    return (time.time() - max(marks)) < window


def discover_weights(extra: list[str], runs_dir: Path | None = None,
                     include_discovered: bool = True) -> list[dict]:
    """找可用的 .pt：`runs/*/weights/best.pt` + 手动指定的路径。

    同时兼容 Ultralytics 默认的 `runs/detect/<name>/weights/best.pt`。
    ⚠️ `id` 必须唯一：不同 run 的权重文件都叫 `best.pt`，用文件名当 id 会互相覆盖。
    """
    found: list[dict] = []
    runs_dir = runs_dir or DEFAULT_RUNS

    def add(path: Path, ident: str, name: str, note: str, training: bool = False,
            progress: dict | None = None, explicit: bool = False) -> None:
        if not path.is_file() or path.suffix.lower() != ".pt":
            return
        if any(f["path"] == str(path) for f in found):
            return
        found.append({
            "id": ident,
            "name": name,
            "path": str(path),
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "note": note,
            "training": training,
            "progress": progress or {},
            "mtime": path.stat().st_mtime,
            "_explicit": explicit,
            "_order": len(found),
        })

    def unique_ident(base: str) -> str:
        candidate = base or "weight"
        n = 2
        while any(f["id"] == candidate for f in found):
            candidate = f"{base}-{n}"
            n += 1
        return candidate

    def weight_ident(path: Path, index: int) -> str:
        if path.name.lower() == "best.pt" and path.parent.name.lower() == "weights":
            run = path.parent.parent.name or path.stem
            outer = path.parent.parent.parent.name
            base = f"{outer}/{run}" if outer.lower() in (
                "detect", "segment", "classify", "pose", "obb"
            ) else run
        else:
            base = path.stem or f"custom{index}"
        return unique_ident(base)

    for i, p in enumerate(extra):
        path = Path(p)
        ident = weight_ident(path, i)
        add(path, ident, ident, "指定对比权重", explicit=True)

    cmds = _training_cmds()
    if include_discovered and runs_dir.is_dir():
        bests = sorted(
            set(runs_dir.glob("*/weights/best.pt"))
            | set(runs_dir.glob("*/*/weights/best.pt")),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        for best in bests:
            run = best.parent.parent.name
            parent = best.parent.parent.parent.name
            ident = unique_ident(run if parent in ("detect", "segment", "classify", "pose", "obb") else f"{parent}/{run}")
            prog = _run_progress(best)
            total, done = prog.get("total"), prog.get("done") or 0
            stale = (time.time() - float(prog.get("updated") or 0)) > 300

            if cmds:
                # 有 train.py 在跑：只有命令行点名这个 run 才算训练中
                training = any(run in c for c in cmds)
            else:
                # 没有 psutil / 没有训练进程：退回「行数 + 是否还在写盘」
                training = (total is not None and done < total and not stale) \
                    or (total is None and _run_in_training(best))

            if training:
                note = f"训练中 {done}/{total}" if total else "训练中"
            elif total and done < total:
                note = f"训练结束 {done}/{total}（提前停止）"
            else:
                note = "训练完成"
            if prog.get("map5095") is not None:
                note += f" · mAP50-95 {prog['map5095']:.3f}"
            add(best, ident, f"{ident} · best", note, training, prog)

    # 命令行显式给出的顺序优先，其后才是自动发现（同组内新→旧）。
    # 这样 launcher 可以把 v15 固定成默认，而不会被刚结束的实验权重抢走。
    found.sort(key=lambda f: (
        0 if f.get("_explicit") else 1,
        f["training"],
        f["_order"] if f.get("_explicit") else -f["mtime"],
    ))
    return found


# ---------------------------------------------------------------- 真值（标注对照）

# 与标注台共享同一套数据目录：
#   data/images/<批次>/xxx.png   原图
#   data/labels/xxx.json|.txt    标注
# 上传文件名（不含扩展名）= stem，命中就返回真值；对不上就 gt=null。

_GT: dict[str, dict] = {}
_RAW: dict[str, Path] = {}
_GT_LOCK = threading.Lock()
_GT_LOADED = False
_GT_CLASS_NAMES: list[str] = []
_SAMPLES: list[dict] = []
_SAMPLE_FILES: dict[str, Path] = {}
_SAMPLES_DIR: Path = DEFAULT_SAMPLES


def _image_size(path: Path) -> tuple[int, int]:
    """读图片宽高：PNG 直接看文件头，其它格式再解码。"""
    try:
        with path.open("rb") as f:
            head = f.read(33)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            import struct
            return struct.unpack(">II", head[16:24])
    except OSError:
        return (0, 0)
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            return (img.shape[1], img.shape[0])
    except (OSError, cv2.error):
        pass
    return (0, 0)


def load_class_names(path: Path) -> list[str]:
    """与标注台共用 `data/classes.json`（格式：{classes:[{name,desc},…]}）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("classes") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        name = it if isinstance(it, str) else (it.get("name") if isinstance(it, dict) else "")
        if name:
            out.append(str(name).strip())
    return out


def load_gt_index(labels_dir: Path | None = None, images_dir: Path | None = None,
                  classes_file: Path | None = None) -> None:
    """索引 `data/labels/*.json`（优先）与 `*.txt`（YOLO 格式兜底）。

    只读、不改：标注台写出的文件，试炼场只拿它当对照组。
    """
    global _GT_LOADED, _GT_CLASS_NAMES
    labels_dir = labels_dir or DEFAULT_LABELS
    images_dir = images_dir or DEFAULT_IMAGES
    with _GT_LOCK:
        if _GT_LOADED:
            return
        _GT_LOADED = True
        _GT_CLASS_NAMES = load_class_names(classes_file or DEFAULT_CLASSES)

        if images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    _RAW.setdefault(p.stem, p)

        if labels_dir.is_dir():
            for p in labels_dir.glob("*.json"):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                size = d.get("size") or []
                if len(size) != 2:
                    continue
                _GT[p.stem] = {
                    "size": [int(size[0]), int(size[1])],
                    "boxes": [b for b in (d.get("boxes") or []) if b.get("cls")],
                }

            # 只有 txt 的标注：用 classes.json 的类名 + 原图尺寸还原成像素框
            for p in labels_dir.glob("*.txt"):
                if p.stem in _GT:
                    continue
                src = _RAW.get(p.stem)
                if src is None or not _GT_CLASS_NAMES:
                    continue
                w, h = _image_size(src)
                if not w or not h:
                    continue
                boxes = []
                try:
                    lines = p.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue
                for line in lines:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        cid = int(float(parts[0]))
                        cx, cy, bw, bh = (float(v) for v in parts[1:5])
                    except ValueError:
                        continue
                    if not 0 <= cid < len(_GT_CLASS_NAMES):
                        continue
                    boxes.append({
                        "cls": _GT_CLASS_NAMES[cid],
                        "x0": round((cx - bw / 2) * w), "y0": round((cy - bh / 2) * h),
                        "x1": round((cx + bw / 2) * w), "y1": round((cy + bh / 2) * h),
                    })
                _GT[p.stem] = {"size": [w, h], "boxes": boxes}

        print(f"真值索引：{len(_GT)} 条标注 / {len(_RAW)} 张原图")


def load_samples(samples_dir: Path | None = None) -> None:
    """示例图：优先读 `samples/samples.json`，没有就扫目录。"""
    global _SAMPLES, _SAMPLE_FILES, _SAMPLES_DIR
    _SAMPLES_DIR = samples_dir or DEFAULT_SAMPLES
    _SAMPLES, _SAMPLE_FILES = [], {}
    d = _SAMPLES_DIR
    if not d.is_dir():
        return

    entries = None
    meta = d / "samples.json"
    if meta.is_file():
        try:
            entries = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = None
    if entries is None:
        entries = [{"file": p.name, "label": p.stem}
                   for p in sorted(d.iterdir())
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS]

    for e in entries:
        if not isinstance(e, dict):
            continue
        path = d / str(e.get("file") or "")
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = path.stem
        _SAMPLE_FILES[stem] = path
        gt = _GT.get(stem, {})
        size = gt.get("size") or list(_image_size(path))
        thumb = d / "thumbs" / f"{stem}.jpg"
        _SAMPLES.append({
            "stem": stem,
            "label": str(e.get("label") or stem),
            "group": str(e.get("group") or "常用微信窗口"),
            "src": f"/api/sample/{stem}",
            "thumb": f"/samples/thumbs/{stem}.jpg" if thumb.is_file() else f"/api/sample/{stem}",
            "width": size[0], "height": size[1],
            "boxes": len(gt.get("boxes") or []),
        })


def gt_for(stem: str, w: int, h: int) -> dict | None:
    """按文件名找标注，并把框缩放到**这次上传的尺寸**（图片可能被压缩过）。"""
    if not stem:
        return None
    entry = _GT.get(stem)
    if not entry:
        return None
    gw, gh = entry["size"]
    if gw <= 0 or gh <= 0:
        return None
    sx, sy = w / gw, h / gh
    boxes = [{
        "cls": b["cls"],
        "x0": round(b["x0"] * sx), "y0": round(b["y0"] * sy),
        "x1": round(b["x1"] * sx), "y1": round(b["y1"] * sy),
    } for b in entry["boxes"]]
    return {
        "name": stem,
        "width": w, "height": h,
        "source": {"width": gw, "height": gh},
        "boxes": boxes,
    }


def sample_list() -> list[dict]:
    return list(_SAMPLES)


# ---------------------------------------------------------------- 推理

class Engine:
    """权重懒加载 + 缓存（Ultralytics 的 YOLO 对象不是线程安全的，加锁）。"""

    def __init__(self, weights: list[dict], imgsz: int, device: str = "0",
                 ensemble_aux: dict[str, str] | None = None) -> None:
        self.weights = {w["id"]: w for w in weights}
        self.default_id = weights[0]["id"] if weights else ""
        self.imgsz = imgsz
        self.device = device
        self.ensemble_aux = dict(ensemble_aux or {})
        self._models: dict[str, object] = {}
        self._aux_models: dict[str, object] = {}
        self._lock = threading.Lock()

    def classes(self, model_id: str) -> list[str]:
        m = self._load(model_id)
        names = getattr(m, "names", {}) or {}
        return [names[k] for k in sorted(names)]

    def _warmup(self, model) -> None:
        try:
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            model.predict(dummy, imgsz=self.imgsz, conf=0.99, device=self.device,
                          verbose=False)
        except Exception:
            pass

    def _load(self, model_id: str):
        with self._lock:
            if model_id in self._models:
                return self._models[model_id]
            from ultralytics import YOLO

            w = self.weights.get(model_id) or next(iter(self.weights.values()))
            m = YOLO(w["path"])
            self._warmup(m)
            self._models[model_id] = m
            return m

    def _load_aux(self, path: str):
        with self._lock:
            if path in self._aux_models:
                return self._aux_models[path]
            from ultralytics import YOLO

            m = YOLO(path)
            self._warmup(m)
            self._aux_models[path] = m
            return m

    def _predict_loaded(self, model, img: np.ndarray, conf: float) -> list[dict]:
        with self._lock:
            res = model.predict(img, imgsz=self.imgsz, conf=conf, device=self.device,
                                verbose=False)[0]
        names = getattr(model, "names", {}) or {}
        out = []
        for b in res.boxes:
            x0, y0, x1, y1 = (int(round(v)) for v in b.xyxy[0].tolist())
            cid = int(b.cls.item())
            out.append({
                "cls": names.get(cid, str(cid)),
                "conf": round(float(b.conf.item()), 3),
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            })
        return out

    def _discover_fallback(self, model_id: str, model, img: np.ndarray, conf: float,
                           boxes: list[dict]) -> list[dict]:
        """深灰描边的发现按钮太小，主模型偶发漏检；用导航 ROI 专项权重兜底。"""
        aux_path = self.ensemble_aux.get(model_id)
        if not aux_path:
            return boxes

        h, w = img.shape[:2]
        centers: list[int] = []
        wechat = next((b for b in boxes if b["cls"] == "wechat_button"), None)
        if wechat:
            icon_h = max(18, wechat["y1"] - wechat["y0"])
            centers.append((wechat["y0"] + wechat["y1"]) // 2 + round(icon_h * 4))
        # 上传图可能是带桌面留白的整屏截图，导航会整体下移；沿左侧扫描多个候选带。
        centers.extend(round(h * f) for f in (0.22, 0.28, 0.33, 0.38, 0.385, 0.44))
        centers = list(dict.fromkeys(max(0, min(h - 1, y)) for y in centers))

        aux = self._load_aux(aux_path)
        crop_h = min(160, h)
        crop_w = min(300, w)
        best = None
        for center_y in centers:
            crop_y0 = max(0, min(h - crop_h, center_y - crop_h // 2))
            crop = img[crop_y0:crop_y0 + crop_h, 0:crop_w]
            if crop.size == 0:
                continue
            found = self._predict_loaded(aux, crop, min(conf, 0.18))
            for b in found:
                if b["cls"] != "discover_button":
                    continue
                mapped = dict(b)
                mapped["y0"] += crop_y0
                mapped["y1"] += crop_y0
                if best is None or mapped["conf"] > best["conf"]:
                    best = mapped
        if best is None:
            return boxes
        best["x0"] = max(0, min(w - 1, best["x0"]))
        best["x1"] = max(1, min(w, best["x1"]))
        best["y0"] = max(0, min(h - 1, best["y0"]))
        best["y1"] = max(1, min(h, best["y1"]))
        # 主模型有时把上方“收藏/朋友圈”图标误认成发现按钮；专项 ROI 命中时以它为准。
        return [b for b in boxes if b["cls"] != "discover_button"] + [best]

    def predict(self, model_id: str, img: np.ndarray, conf: float) -> tuple[list[dict], float]:
        m = self._load(model_id)
        t0 = time.perf_counter()
        out = self._predict_loaded(m, img, conf)
        out = self._discover_fallback(model_id, m, img, conf, out)
        out.sort(key=lambda d: (d["y0"], d["x0"]))
        return out, (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------- 预设

PRESET_GROUPS: list[tuple[str, str, list[str]]] = [
    ("nav", "导航组", ["wechat_button", "discover_button"]),
    (
        "chat",
        "会话消息组",
        [
            "session_item",
            "unread_session",
            "chat_title",
            "msg_bubble_other",
            "msg_bubble_self",
            "msg_input",
            "send_button",
        ],
    ),
    ("search", "搜索组", ["search_entry", "search_item"]),
    (
        "favorite",
        "收藏组",
        ["favorite_button", "favorite_record", "favorite_search", "cancel_button"],
    ),
    (
        "moments",
        "朋友圈发布",
        [
            "moments_entry",
            "discover_moments_item",
            "publish_button",
            "moments_cancel_button",
            "moment_text_input",
            "moment_selected_image",
            "moment_image_picker",
        ],
    ),
    (
        "friend_moments",
        "好友朋友圈流程",
        [
            "chat_info_button",
            "chat_member_avatar",
            "profile_moments_entry",
            "friend_moment_item",
            "moment_more_button",
            "moment_like_button",
            "moment_comment_button",
            "moment_comment_input",
            "moment_comment_send_button",
        ],
    ),
]


def build_presets(classes: list[str]) -> list[dict]:
    """用固定业务分组覆盖全部已知类别，未覆盖的新类别统一进「其他组」。"""
    available = set(classes)
    out: list[dict] = [{"id": "all", "name": "全部类别", "desc": "不筛选", "classes": []}]
    assigned: set[str] = set()

    for group_id, group_name, members in PRESET_GROUPS:
        present = [name for name in members if name in available]
        if not present:
            continue
        out.append({
            "id": f"group:{group_id}",
            "name": group_name,
            "desc": "、".join(present),
            "classes": present,
        })
        assigned.update(present)

    remaining = [name for name in classes if name not in assigned]
    if remaining:
        out.append({
            "id": "group:other",
            "name": "其他组",
            "desc": "、".join(remaining),
            "classes": remaining,
        })

    for name in classes:
        out.append({"id": f"only:{name}", "name": f"只看 {name}", "desc": "", "classes": [name]})
    return out

def color_for(cls: str, classes: list[str]) -> list[int]:
    idx = classes.index(cls) if cls in classes else 0
    r, g, b = PALETTE[idx % len(PALETTE)]
    return [r, g, b]


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "yolo-toolkit-playground/1.0"
    engine: Engine = None          # 由 main() 注入
    max_side: int = MAX_SIDE

    # ---- 工具
    def log_message(self, fmt: str, *args) -> None:      # 只打一行，别刷屏
        print(f"  {self.address_string()} {fmt % args}")

    def send_json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".svg": "image/svg+xml", ".ico": "image/x-icon",
        }.get(path.suffix.lower(), "application/octet-stream")
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ---- 路由
    def do_GET(self) -> None:
        u = urlparse(self.path)
        path = unquote(u.path)
        if path in ("/", "/index.html"):
            return self.send_file(WEB / "index.html")
        if path == "/api/meta":
            return self.send_json(self.meta())
        if path == "/api/samples":
            return self.send_json({"ok": True, "samples": sample_list()})
        if path.startswith("/api/sample/"):
            stem = path[len("/api/sample/"):]
            src = _SAMPLE_FILES.get(stem)
            if src is None or not src.is_file():
                return self.send_json({"ok": False, "error": "没有这张示例图"}, 404)
            return self.send_file(src)
        if path.startswith("/samples/"):
            target = (_SAMPLES_DIR / path[len("/samples/"):]).resolve()
            if _SAMPLES_DIR.resolve() in target.parents and target.is_file():
                return self.send_file(target)
            return self.send_json({"ok": False, "error": "文件不存在"}, 404)
        if path == "/api/health":
            return self.send_json({"ok": True})
        if path.startswith("/web/"):
            target = (WEB / path[len("/web/"):]).resolve()
            if WEB.resolve() in target.parents and target.is_file():
                return self.send_file(target)
            return self.send_json({"ok": False, "error": "文件不存在"}, 404)
        if path == "/favicon.ico":
            return self.send_json({"ok": False}, 404)
        self.send_json({"ok": False, "error": f"未知路径 {path}"}, 404)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/annotate":
            return self.annotate(q)
        self.send_json({"ok": False, "error": "未知接口"}, 404)

    # ---- 业务
    def meta(self) -> dict:
        eng = self.engine
        limits = {"maxBodyMB": MAX_BODY // (1024 * 1024), "maxSide": self.max_side,
                  "imgsz": eng.imgsz}
        device = "CPU" if str(eng.device).lower() == "cpu" else "GPU"
        if not eng.weights:
            return {
                "ok": True, "models": [], "defaultModel": "", "classes": [],
                "presets": [], "colors": {}, "limits": limits, "device": device,
                "samples": sample_list(), "gtCount": len(_GT),
                "warning": "没有找到权重：用 --weights 指定 .pt，"
                           "或把训练产物放到 runs/*/weights/best.pt",
            }
        first = eng.default_id
        try:
            classes = eng.classes(first)
        except Exception as e:      # 设备不可用 / 权重损坏：给页面一句能看懂的话
            return {"ok": False,
                    "error": f"加载权重失败：{type(e).__name__}: {e}"
                             "（没有 GPU 时加 --device cpu）"}
        return {
            "ok": True,
            "models": [{k: v for k, v in w.items() if k not in ("mtime", "_explicit", "_order")}
                       for w in eng.weights.values()],
            "defaultModel": first,
            "classes": classes,
            "presets": build_presets(classes),
            "colors": {c: color_for(c, classes) for c in classes},
            "limits": limits,
            "device": device,
            "samples": sample_list(),
            "gtCount": len(_GT),
        }

    def annotate(self, q: dict) -> None:
        if not self.engine.weights:
            return self.send_json({
                "ok": False,
                "error": "还没有可用权重：用 --weights 指定 .pt，或把训练产物放到 runs/ 下",
            }, 400)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            return self.send_json({"ok": False, "error": "空请求体"}, 400)
        if n > MAX_BODY:
            return self.send_json({"ok": False, "error": f"图片太大（上限 {MAX_BODY // 1048576} MB）"}, 413)

        raw = self.rfile.read(n)
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return self.send_json({"ok": False, "error": "解码失败：不是有效的 PNG/JPG/WebP"}, 400)

        h, w = img.shape[:2]
        scale = 1.0
        if max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        model_id = (q.get("model") or [self.engine.default_id])[0]
        try:
            conf = float((q.get("conf") or ["0.25"])[0])
        except ValueError:
            conf = 0.25
        preset = (q.get("preset") or ["all"])[0]

        try:
            boxes, ms = self.engine.predict(model_id, img, conf)
        except Exception as e:      # 推理失败要能看见原因，别只留 500
            traceback.print_exc()
            return self.send_json({"ok": False, "error": f"推理失败：{type(e).__name__}: {e}"}, 500)

        classes = self.engine.classes(model_id)
        for b in boxes:
            b["color"] = color_for(b["cls"], classes)
        keep = preset
        if preset.startswith("only:"):
            keep = preset[len("only:"):]
        elif preset != "all":
            group = next((p for p in build_presets(classes) if p["id"] == preset), None)
            keep = None if not group else ",".join(group["classes"])
        wanted = None if keep in (None, "all") else set(keep.split(","))
        if wanted is not None:
            boxes = [b for b in boxes if b["cls"] in wanted]

        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        data_url = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

        # 真值对照：按**上传文件名**去找同一张图的标注（示例图会自动命中）。
        name = (q.get("name") or [""])[0]
        gt_mode = (q.get("gt") or ["auto"])[0]
        gt = gt_for(Path(name).stem, w, h) if gt_mode != "off" else None
        if gt is not None and wanted is not None:
            # 预设已经把预测裁到某一组类别，真值也要裁 ——
            # 否则「只看输入区」时，别的类的标注全会显示成「漏检」，那是假信息。
            gt["boxes"] = [b for b in gt["boxes"] if b["cls"] in wanted]

        self.send_json({
            "ok": True, "model": model_id, "ms": round(ms, 1), "conf": conf,
            "width": w, "height": h, "scale": round(scale, 4),
            "origWidth": int(round(w / scale)), "origHeight": int(round(h / scale)),
            "image": data_url, "boxes": boxes, "classes": classes,
            "gt": gt,
        })


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO 试炼场：验一个权重在你自己的图上框得准不准")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--weights", default="", help="逗号分隔的 .pt；留空从 --runs 自动发现")
    ap.add_argument("--runs", default=str(DEFAULT_RUNS),
                    help="权重搜索目录（默认 runs/，支持 runs/*/weights/best.pt）")
    ap.add_argument("--no-auto", action="store_true",
                    help="只使用 --weights 指定的权重，不扫描 --runs")
    ap.add_argument("--ensemble-primary", default="",
                    help="组合模型的主权重（完整页面检测）")
    ap.add_argument("--ensemble-aux", default="",
                    help="组合模型的导航 ROI 专项权重（补齐发现按钮）")
    ap.add_argument("--ensemble-name", default="v16",
                    help="组合模型在页面上的 id")
    ap.add_argument("--labels", default=str(DEFAULT_LABELS),
                    help="标注目录（默认 data/labels，与标注台共用）")
    ap.add_argument("--images", default=str(DEFAULT_IMAGES),
                    help="原图目录（默认 data/images，与标注台共用）")
    ap.add_argument("--classes", default=str(DEFAULT_CLASSES),
                    help="类别定义 JSON（默认 data/classes.json，用于解析 YOLO txt）")
    ap.add_argument("--samples", default=str(DEFAULT_SAMPLES),
                    help="示例图目录（默认 samples/）")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--conf", type=float, default=0.25, help="页面上还能改，这里只是默认值")
    ap.add_argument("--device", default="0",
                    help="0 = 第一块 GPU；cpu = 不用 GPU（训练占着显存时用这个）")
    ap.add_argument("--open", dest="open_browser", action="store_true")
    args = ap.parse_args()

    extra = [p.strip() for p in args.weights.split(",") if p.strip()]
    weights = discover_weights(extra, Path(args.runs), include_discovered=not args.no_auto)
    ensemble_aux: dict[str, str] = {}
    if args.ensemble_primary and args.ensemble_aux:
        primary = discover_weights([args.ensemble_primary], Path(args.runs), include_discovered=False)
        aux_path = Path(args.ensemble_aux)
        if primary and aux_path.is_file():
            entry = dict(primary[0])
            entry.update({
                "id": args.ensemble_name,
                "name": f"{args.ensemble_name} · 深色发现修复",
                "note": "v15 主检测 + 深色导航 ROI 兜底",
                "size_mb": round(entry["size_mb"] + aux_path.stat().st_size / 1e6, 1),
            })
            weights.insert(0, entry)
            ensemble_aux[args.ensemble_name] = str(aux_path)
        else:
            print("⚠️ 组合模型路径无效，v16 未启用")
    if not weights:
        print("⚠️ 没找到任何 .pt 权重，页面仍会启动，但推理不可用。")
        print("   → 用 --weights 指定，或把训练产物放到 runs/*/weights/best.pt")

    load_gt_index(Path(args.labels), Path(args.images), Path(args.classes))
    load_samples(Path(args.samples))

    Handler.engine = Engine(weights, args.imgsz, args.device, ensemble_aux)
    Handler.max_side = args.max_side

    if weights:
        print("可用权重：")
        for w in weights:
            mark = "  ⏳ 训练中" if w["training"] else ""
            print(f"  · {w['name']:<28} {w['size_mb']:>6} MB  {w['note']}{mark}")
        print(f"  默认：{weights[0]['id']}")
    print(f"\n试炼场: http://{args.host}:{args.port}/   "
          f"(conf {args.conf}, 长边上限 {args.max_side}, 设备 {args.device})")
    print(f"  示例图: {len(_SAMPLES)} 张（{args.samples}）")
    print(f"  真值  : {len(_GT)} 条（{args.labels}）")

    srv = Server((args.host, args.port), Handler)
    if args.open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(f"http://{args.host}:{args.port}/")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
