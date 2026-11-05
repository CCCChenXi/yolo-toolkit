# YOLO 工具箱（yolo-toolkit）

![selftest](https://github.com/CCCChenXi/yolo-toolkit/actions/workflows/selftest.yml/badge.svg)

两个**独立、零构建**的本地小工具，补齐 BYOM（Bring Your Own Model）里最容易缺的两环：

| 工具 | 回答的问题 | 端口 |
| --- | --- | --- |
| **标注台** `annotator/` | 「这批图怎么标、标到哪了、标得对不对？」 | `8766` |
| **试炼场** `playground/` | 「这个权重在我自己的图上，框得准不准？」 | `8792` |

它们共享同一套 `data/` 目录：标注台写出的标签，试炼场直接拿来当**真值**做预测对照。

![演示](docs/images/demo.gif)

> 为什么不是「训练脚本」：训练交给 Ultralytics，本项目只做**数据入口**和**验收出口**。
> 两个工具都不绑定任何业务，图片、类别、权重全部由使用者提供。

---

## 快速开始

```powershell
cd yolo-toolkit

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

启动：

```powershell
# 标注台（只需要 opencv，不加载模型）
python annotator\app.py --open
# http://127.0.0.1:8766/

# 试炼场（需要 ultralytics + 一个 .pt 权重）
python playground\server.py --open --device cpu
# http://127.0.0.1:8792/
```

Windows 也可以直接双击：

```text
start-annotator.bat
start-playground.bat
```

只装其中一个：

```powershell
pip install -r requirements-annotator.txt   # 标注台
pip install -r requirements-playground.txt  # 试炼场
```

---

## 目录

```text
yolo-toolkit/
├── annotator/
│   ├── app.py              标注台（标准库 HTTP + OpenCV）
│   ├── classes.py          类别定义（data/classes.json 的读写）
│   └── web/                前端（原生 HTML/CSS/JS，无构建）
├── playground/
│   ├── server.py           试炼场（标准库 HTTP + Ultralytics）
│   └── web/
├── data/                   ← 两个工具共用（默认不进 git）
│   ├── images/             原图
│   ├── labels/             YOLO txt + 人读 json
│   ├── prelabel/           可选：预标注来源
│   └── classes.json        类别定义（首次启动自动创建）
├── runs/                   ← 训练产物（默认不进 git）
├── samples/                合成示例图（脚本生成，无真实截图）
├── tools/
│   ├── make_samples.py     重新生成示例图
│   └── prelabel.py         用 YOLO 权重批量生成预标注
├── docs/
│   ├── annotator.md
│   ├── playground.md
│   └── data-format.md       标注格式、类别、训练接入
├── requirements*.txt
└── start-*.bat
```

---

## 一、标注台（annotator）

### 能做什么

- **筛图**：按状态（已检查 / 未检查 / 待确认预标注 / 有标注 / 无标注）、类别、主题、分组、批次、关键词筛选。
- **画框 / 改框**：拖拽画框、多选整组移动、方向键 1px 微调、复制粘贴、撤回重做。
- **固定框大小**：适合列表行、按钮这类等尺寸目标；开一次可以连续铺一排。
- **类别管理**：增删改名、调整顺序，保存时**按类别名重映射**已有标注，并自动备份到 `data/.history/_classes-*`。
- **进度与质检**：每张图可标「已检查」；预标注框显示为虚线，确认后变实线。
- **历史版本**：每张图自动保留最近 30 份快照，可回滚。
- **上传**：顶栏「＋ 图片」支持多选 / 拖拽 / **整个文件夹上传**，按批次落到 `data/images/<批次>/`。
- **文件夹输入 / 输出**：顶栏「文件夹」可以直接挂一个已有的图片目录（只读扫描，不复制），
  标注写到另一个输出目录；路径可以手填，也可以点「浏览」在页面里逐级选目录。
- **预标注**：`tools/prelabel.py` 用任意 YOLO 权重批量出预标注，页面「文件夹 → 导入预标注」一键导入。

### 产物格式

每张图两个文件，stem 与图片文件名一致：

```text
data/labels/<stem>.txt    YOLO：class_id cx cy w h（归一化 0~1）
data/labels/<stem>.json   人读元数据：像素坐标、origin、conf、reviewed、尺寸
```

`.txt` 可以直接用于 Ultralytics 训练；`.json` 是给标注台和试炼场做对照用的。

完整的字段说明、坐标口径、`classes.json` 和训练目录要求见
[`docs/data-format.md`](docs/data-format.md)。

> ⚠️ 训练时标签要和图片目录**镜像**：`images/batch-a/001.png` 对应
> `labels/batch-a/001.txt`。标注台默认把标签平铺在 `data/labels/` 根目录，
> 图片在子目录时训练前需要调整，详见格式文档。

### 常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--port` | `8766` | 端口 |
| `--images`（别名 `--raw`） | `data/images` | 图片目录 |
| `--labels` | `data/labels` | 标注读写目录 |
| `--prelabel` | `data/prelabel` | 预标注来源 |
| `--classes` | `data/classes.json` | 类别定义 |
| `--seed` | off | 导入预标注（已存在的不覆盖） |
| `--seed-overwrite` | off | 导入并覆盖 |
| `--sync-prelabel` | off | 只覆盖未检查 / 无手工框的图 |
| `--open` | off | 启动后自动开浏览器 |

### 预标注怎么用

```powershell
# 1) 用任意 YOLO 权重给 data/images 批量出预标注
python tools\prelabel.py `
  --weights runs\your-run\weights\best.pt `
  --images data\images --out data\prelabel --device cpu

# 2) 导入
#    页面：顶栏「文件夹 → 导入预标注」
#    或者：python annotator\app.py --seed
```

规则：

- **不需要先标注**：预标注是拿已有权重做推理，不是 few-shot。只有完全没有权重时，
  才需要先手工标一批、训出第一版；
- 预标注框是**虚线**，确认后变实线；
- `R` 标记已检查时会一并确认本图全部预标注；
- `--sync-prelabel` 只刷新「没检查过且没有手工框」的图，不会覆盖你改过的；
- `prelabel.py` 会检查模型类别与 `data/classes.json` 是否一致，不一致直接中止（避免框错类）。

### 常用快捷键

| 键 | 作用 |
| --- | --- |
| `A` / `D` | 上一张 / 下一张 |
| `N` | 下一张未检查 |
| `R` | 标记已检查（同时确认本图全部预标注） |
| `B` / `H` / `M` | 画框 / 平移 / 框选 |
| `1–9 0 - = \` | 切换当前类别（选中框时批量改类） |
| `G` | 固定框大小 开 / 关 |
| `Ctrl+Z` / `Ctrl+Shift+Z` | 撤回 / 重做 |
| `Del` | 删除选中框 |
| `F` / `V` / `L` | 适应窗口 / 显隐框 / 显隐类名 |
| `Tab` | 全屏画布 |
| `?` | 全部快捷键 |

详细说明见 [`docs/annotator.md`](docs/annotator.md)。

---

## 二、试炼场（playground）

### 能做什么

- **上传即测**：拖拽 / 选择 / `Ctrl+V`，后端压缩到长边 ≤1600 后推理。
- **多权重**：自动发现 `runs/*/weights/best.pt`（也兼容 `runs/detect/*/weights/best.pt`），页面切换。
- **训练中识别**：读 `args.yaml` + `results.csv` 判断进度；正在覆写的 `best.pt` 不会被抢成默认值。
- **对比全部权重**：同一张图跑每个权重，列出框数 / 耗时 / 命中 / 漏检 / 误检 / P / R / F1。
- **预测 vs 真值**：上传文件名能对上 `data/labels/<stem>.json|txt` 时自动叠加人工标注，按 IoU 0.5/0.75/0.9 重算。
- **逐类观察**：每类独立显隐 / 只看；点框与结果行互相高亮。
- **导出**：保存标注图、存对照图、复制 JSON。

### 权重从哪来

优先级从高到低：

```text
--weights a.pt,b.pt
runs/*/weights/best.pt
runs/*/*/weights/best.pt        # Ultralytics 默认 runs/detect/<name>/weights/
```

没有权重也能启动页面，只是推理会提示「没有可用权重」。

### 常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--port` | `8792` | 端口 |
| `--weights` | 空 | 逗号分隔的 `.pt` |
| `--runs` | `runs` | 自动发现权重的目录 |
| `--labels` | `data/labels` | 真值目录（与标注台共用） |
| `--images` | `data/images` | 原图目录（解析 txt 真值时取尺寸） |
| `--classes` | `data/classes.json` | 类别名（解析 txt 真值） |
| `--samples` | `samples` | 示例图目录 |
| `--imgsz` | `960` | 推理尺寸 |
| `--device` | `0` | `0` = 第一块 GPU；`cpu` = 不用 GPU |
| `--max-side` | `1600` | 上传图片长边上限 |
| `--open` | off | 启动后自动开浏览器 |

> 训练正在占显存时用 `--device cpu`，否则会和训练抢 GPU。

详细说明见 [`docs/playground.md`](docs/playground.md)。

---

## 三、推荐工作流

```text
1. 定类别
   python annotator\app.py --open
   → 右栏「类别 → 管理」改名 / 新增 / 删除

2. 标数据
   拖图片进页面 → 画框 → R 标记已检查

3. 训练
   yolo detect train data=... model=yolo11n.pt imgsz=960 epochs=100

4. 验权重
   python playground\server.py --open --device cpu
   → 上传一张「文件名与标注一致」的图，直接看漏检 / 误检 / P / R
   → 或点「对比全部权重」，看哪一版最稳

5. 回到第 2 步补标
```

试炼场的真值匹配规则很简单：**上传文件名（不含扩展名）= 标注文件名（不含扩展名）**。
从标注台拖出去的原图天然满足这个条件；改过名的图不会显示对照，也不会伪造「0 漏检」。

---

## 四、边界与注意事项

- **只监听 127.0.0.1，没有鉴权**。不要往公网放。
- 同一时刻只加载一个模型对象（试炼场内部有锁），多人同时点会排队。
- 试炼场的真值索引在启动时读一次；标注台新增标注后**重启试炼场**才能看到。
- `data/`、`runs/`、`*.pt` 默认都在 `.gitignore` 里：图片、标注、权重都是使用者自己的数据。
- 仓库里**没有**任何真实截图；`samples/` 是 `tools/make_samples.py` 画的合成界面。
- 标注台的「预标注」是可选能力：没有 `data/prelabel/` 就纯手工标，不影响任何功能。

---

## 五、许可证

**AGPL-3.0**，见 [`LICENSE`](LICENSE)。

原因：试炼场依赖 **Ultralytics**，它是 AGPL-3.0。标注台本身只依赖 OpenCV/NumPy，
如果你只想用标注台，可以在自己的项目里单独按更宽松的许可证使用它的代码。
第三方组件说明见 [`NOTICE`](NOTICE)。

> 以上不构成法律意见。
