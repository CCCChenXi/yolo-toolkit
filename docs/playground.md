# 试炼场（playground）

回答一个问题：**「这个权重在我自己的图上，框得准不准？」**

它不做训练、不改数据，只做「上传 → 推理 → 画框 → 对照」。

```powershell
python playground\server.py --open --device cpu
# http://127.0.0.1:8792/
```

需要 `ultralytics`（会带 PyTorch）。没有 GPU 时加 `--device cpu`。

---

## 1. 权重

### 自动发现

```text
runs/*/weights/best.pt
runs/*/*/weights/best.pt          # Ultralytics 默认 runs/detect/<name>/weights/
```

`--runs` 可以改搜索根目录：

```powershell
python playground\server.py --runs D:\train\outputs
```

### 手动指定

```powershell
python playground\server.py --weights a.pt,b.pt
```

多个权重会在页面下拉框里切换，也可以点「对比全部权重」。

### 训练中 / 已完成

对自动发现的每个 `best.pt`，会读同目录的 `args.yaml` 与 `results.csv`：

- 总 epoch、已完成 epoch、最后一行的 `mAP50` / `mAP50-95`；
- 如果命令行里有 `train.py` 正在跑，并且点名了这个 run，标成「训练中」；
- 没有 `psutil` 时退回「行数 + 文件是否还在写」判断。

**训练中的权重不会抢默认值**：那个 `best.pt` 还在被覆写，加载它可能拿到半成品。

> 装了 `psutil`（`requirements.txt` 里已包含）判断最准；没装也能用。

---

## 2. 真值对照

这是试炼场和「随便画个框」最大的区别。

### 匹配规则

**上传文件名（不含扩展名）= 标注文件名（不含扩展名）**。

标注来自与标注台共用的 `data/labels/`：

```text
data/labels/001.json   优先（含像素坐标，最准）
data/labels/001.txt    YOLO 格式兜底（用 data/classes.json 的类名还原）
```

原图在 `data/images/`，用于给 txt 补尺寸。

### 页面上能看到

- 虚线 = 人工标注，实线 = 模型预测；
- 顶部直接给：标注数、命中、漏检、误检；
- IoU 可切 `0.50 / 0.75 / 0.90`，换阈值只重算配对，**不重新推理**；
- 「漏检」列表排在最前，点一行会高亮对应的标注框；
- 预测里没有对应标注的框标 `FP`。

### 匹配不上怎么办

改名后的图不会显示对照条，也不会伪造「0 漏检」。想对照就把文件名改回去，或从标注台直接拖原图。

### 预设

试炼场使用固定业务分组，不再按类名前缀临时拼组：

- **导航组**：`wechat_button`、`discover_button`
- **会话消息组**：`session_item`、`unread_session`、`chat_title`、`msg_bubble_other`、`msg_bubble_self`、`msg_input`、`send_button`
- **搜索组**：`search_entry`、`search_item`
- **收藏组**：`favorite_button`、`favorite_record`、`favorite_search`、`cancel_button`
- **朋友圈组**：`moments_entry`、`publish_button`、`moments_cancel_button`
- **其他组**：未来新增但尚未配置分组的类别会自动进入这里
- 每个类别仍保留一个「只看 X」入口

分组必须覆盖全部类别；新增类别后如果没有加入固定分组，会自动落入「其他组」，不会从试炼台中消失。

换预设会在服务端过滤，需要重新推理。

---

### 当前本机预设

Windows 双击 `start-wechat-playground.bat` 会：

- 自动扫描 `D:\陈曦\projects\wechat-vision\training\runs\**\weights\best.pt`
- 额外加入 `models\search_item_yolo26n_v2.pt`
- 使用本仓库 `data/classes.json`
- 默认设备 `0`（第一块 GPU）

示例图已换成真实微信界面，覆盖：

- 会话消息（浅色）
- 搜索 / 会话消息（深色）
- 未读会话（浅色）
- 发现 / 朋友圈入口（浅色、深色）
- 收藏（浅色、深色）
- 朋友圈发布（浅色、深色）

---

## 3. 多权重对比

点「对比全部权重」，同一张图依次跑每个模型，列出：

```text
权重 · 框数 · 耗时 · 命中 · 漏检 · 误检 · P · R · F1
```

F1 最高的一行蓝底；点一行直接切到那个权重。

用途：

- 判断「新训的版本是不是真的更好」；
- 判断「换个模型大小值不值」；
- 看同一张图不同权重的框差异，而不是只盯一个 mAP。

> 第一轮要加载每个模型，可能十几秒；之后同一张图切换很快。

---

## 4. 页面操作

| 操作 | 说明 |
| --- | --- |
| 上传 | 拖拽 / 点上传区 / `Ctrl+V`；PNG、JPG、WebP，默认 ≤8 MB |
| 缩放 | 适应 / 1:1 / 2×；1:1 时容器宽度 = 图片像素宽 |
| 标签开关 | 关掉后只显示框；悬停 / 选中的框仍显示类名 |
| 逐类隐藏 / 只看 | 结果面板每类两个图标；隐藏只影响显示，不重新推理 |
| 框 ↔ 结果行 | 点框高亮结果行；点结果行高亮框 |
| 保存标注图 | 按原尺寸把框和标签画进 PNG（隐藏的类不画） |
| 存对照图 | 虚线画标注（漏检用红实线）+ 预测 + 顶部指标 |
| 复制 JSON | `{model, conf, image:{…}, boxes[], gt:{…}}` |

键盘：`←/→` 逐个框切换（只走没隐藏的类），`Esc` 取消，`G` 开关标注框，`L` 开关标签。

---

## 5. 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 只监听本机 |
| `--port` | `8792` | 端口 |
| `--weights` | 空 | 逗号分隔的 `.pt` |
| `--runs` | `runs` | 自动发现权重的根目录 |
| `--labels` | `data/labels` | 真值目录 |
| `--images` | `data/images` | 原图目录 |
| `--classes` | `data/classes.json` | 类别名（解析 txt 真值） |
| `--samples` | `samples` | 示例图目录 |
| `--imgsz` | `960` | 推理尺寸 |
| `--max-side` | `1600` | 长边上限，超过先压缩 |
| `--conf` | `0.25` | 页面滑块的默认值 |
| `--device` | `0` | `0` = 第一块 GPU；`cpu` = 不用 GPU |
| `--open` | off | 启动后自动开浏览器 |

---

## 6. HTTP 接口

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/api/meta` | 权重、类别、预设、配色、限制、示例图、真值数量 |
| GET | `/api/samples` | 示例图清单 |
| GET | `/api/sample/<stem>` | 示例图原图 |
| GET | `/samples/<path>` | 示例图缩略图等静态文件 |
| GET | `/api/health` | 探活 |
| POST | `/api/annotate?model=&conf=&preset=&name=&gt=auto` | body 是图片字节；返回压缩图（data URL）、框、耗时、真值 |

返回的坐标是**压缩后图片的像素**；`scale` / `origWidth` / `origHeight` 告诉前端原图被压缩了多少。
前端按百分比铺框，所以窗口缩放不会错位。

---

## 7. 性能与设备

- 首次加载模型会做一次空跑预热（CUDA context / 内核编译），所以第一张图不会显示成 1 秒；
- 之后的耗时是纯 `predict`；
- 训练正在跑时用 `--device cpu`，否则会和训练抢显存（实测会把训练从 2.5 it/s 拖到 0.1 it/s）；
- 单模型内部有锁，多人同时请求会排队；
- 上传图不落盘：解码 → 压缩 → 推理 → 只把压缩后的 JPEG 回给前端。

---

## 8. 常见问题

**启动后页面说「没有可用权重」？**
用 `--weights` 指定 `.pt`，或把训练产物放到 `runs/*/weights/best.pt`。页面仍可打开，只是推理不可用。

**`CUDA out of memory` / 训练变慢？**
加 `--device cpu`，或等训练结束。

**上传后没有「对照标注」条？**
文件名没对上 `data/labels/<stem>.json|txt`，或试炼场是在标注之前启动的（真值索引只在启动时读一次，重启即可）。

**P / R 全是 0？**
先确认类别名一致：模型的 `names` 与 `data/classes.json` 不是同一套时，IoU 配对会全部落空。试炼场只按**类别名**配对，不按 id。

**能当标注工具用吗？**
不能。试炼场只读不写；要改标注去标注台。

**能放公网吗？**
不要。没有鉴权，任何人都能上传图片并调用本机模型。
