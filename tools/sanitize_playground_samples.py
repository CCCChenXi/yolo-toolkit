"""Replace personal content in the local WeChat playground sample images."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def avatar(size: int, text: str, color: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((0, 0, size - 1, size - 1), fill=(*color, 255))
    f = font(max(11, size // 3), True)
    box = d.textbbox((0, 0), text, font=f)
    d.text(((size - (box[2] - box[0])) / 2, (size - (box[3] - box[1])) / 2 - box[1]), text, font=f, fill="white")
    return im


def paste_avatar(im: Image.Image, box: tuple[int, int, int, int], text: str, color: tuple[int, int, int]):
    x0, y0, x1, y1 = box
    size = min(x1 - x0, y1 - y0)
    av = avatar(size, text, color)
    im.paste(av, (x0, y0), av)


def fill_box(draw: ImageDraw.ImageDraw, box, color):
    draw.rectangle(box, fill=color)


def sanitize_chat(path: Path, *, dark: bool = False):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im)
    panel = (32, 32, 32) if dark else (255, 255, 255)
    rail = (26, 26, 26) if dark else (232, 232, 232)
    sidebar = (30, 30, 30) if dark else (246, 246, 246)
    line = (55, 55, 55) if dark else (225, 225, 225)
    text = (235, 235, 235) if dark else (36, 36, 36)
    muted = (160, 160, 160) if dark else (115, 115, 115)
    other = (44, 44, 44) if dark else (246, 246, 246)
    mine = (22, 104, 72) if dark else (149, 236, 94)
    selected = (24, 92, 67) if dark else (43, 185, 112)

    # Top-left account avatar.
    fill_box(d, (18, 44, 55, 82), rail)
    paste_avatar(im, (23, 49, 50, 77), "ME", (56, 128, 220))

    if w < 800:
        rail_w, list_w, content_x = 60, 297, 298
        title_y0, title_y1, content_y1 = 36, 76, min(h, 797)
    else:
        rail_w, list_w, content_x = 60, 246, 246
        title_y0, title_y1, content_y1 = 36, 75, min(h, 927)

    # Header title.
    fill_box(d, (content_x, title_y0, w, title_y1), panel)
    d.line((content_x, title_y1, w, title_y1), fill=line, width=1)
    d.text((content_x + 14, title_y0 + 10), "客户 A｜产品咨询", font=font(15, True), fill=text)

    # Replace every visible session row with a neutral template row.
    row_y = 80
    row_h = 65
    row_count = max(1, (h - row_y) // row_h)
    for i in range(row_count):
        y0 = row_y + i * row_h
        y1 = min(y0 + row_h, h)
        bg = selected if i == 2 else sidebar
        d.rectangle((rail_w, y0, list_w, y1), fill=bg)
        d.line((rail_w, y1 - 1, list_w, y1 - 1), fill=line, width=1)
        paste_avatar(im, (rail_w + 7, y0 + 11, rail_w + 43, y0 + 47), chr(65 + i % 6), (72 + i * 17 % 120, 120, 205))
        customer_names = ["客户 A｜产品咨询", "客户 B｜价格咨询", "售后群 C", "客户 D｜方案咨询", "客户 E｜转人工"]
        previews = ["请问这个产品怎么收费？", "想了解功能和服务内容", "收到，我帮您确认一下", "可以发一份方案吗？", "好的，我稍后回复您"]
        d.text((rail_w + 51, y0 + 10), customer_names[i % len(customer_names)], font=font(13, True), fill=text)
        d.text((rail_w + 51, y0 + 32), previews[i % len(previews)], font=font(11), fill=muted)

    # Replace chat body and input with generic bubbles.
    fill_box(d, (content_x, title_y1, w, h), panel)
    d.text((content_x + 24, title_y1 + 34), "客户：你好，我想了解一下你们的产品。", font=font(14), fill=text)
    d.rounded_rectangle((content_x + 20, title_y1 + 54, content_x + 225, title_y1 + 92), radius=5, fill=other)
    d.text((content_x + 32, title_y1 + 65), "请问价格、功能还是售后？", font=font(12), fill=text)
    d.rounded_rectangle((content_x + 20, title_y1 + 108, content_x + 255, title_y1 + 146), radius=5, fill=other)
    d.text((content_x + 32, title_y1 + 119), "主要是价格，能发一份方案吗？", font=font(12), fill=text)
    rx = min(w - 20, content_x + 330)
    d.rounded_rectangle((rx - 200, title_y1 + 180, rx, title_y1 + 218), radius=5, fill=mine)
    d.text((rx - 188, title_y1 + 191), "可以，我先整理后发您。", font=font(12), fill=(25, 25, 25) if not dark else text)

    input_y = max(title_y1 + 240, h - 136)
    d.rounded_rectangle((content_x + 14, input_y, w - 20, h - 24), radius=8, outline=line, width=1, fill=panel)
    d.text((content_x + 30, input_y + 17), "输入客服回复…", font=font(13), fill=muted)
    im.save(path)
    return im


def sanitize_search(path: Path):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    dark = (31, 31, 31)
    panel = (43, 43, 43)
    muted = (170, 170, 170)
    text = (235, 235, 235)

    fill_box(d, (18, 40, 64, 100), (25, 25, 25))
    paste_avatar(im, (23, 51, 53, 81), "ME", (56, 128, 220))
    fill_box(d, (91, 40, 489, 95), dark)
    # Search input.
    d.rounded_rectangle((96, 61, 482, 82), radius=7, fill=panel, outline=(57, 57, 57), width=1)
    d.text((108, 64), "示例搜索", font=font(12), fill=muted)
    # Clear the entire search panel so headings and footer rows cannot leak names.
    fill_box(d, (91, 95, 489, 875), dark)
    d.text((108, 99), "示例搜索结果", font=font(12, True), fill=text)
    # Chat header and right body.
    fill_box(d, (489, 40, 1184, 84), dark)
    d.text((505, 52), "客户 A｜产品咨询", font=font(15, True), fill=text)
    fill_box(d, (489, 84, 1184, 782), dark)
    d.rounded_rectangle((550, 125, 760, 164), radius=5, fill=(52, 52, 52))
    d.text((565, 137), "客户：请问这个产品怎么收费？", font=font(12), fill=text)
    d.rounded_rectangle((550, 180, 802, 219), radius=5, fill=(52, 52, 52))
    d.text((565, 192), "客服：您好，我在的～", font=font(12), fill=text)
    # Result rows.
    y_positions = [130, 208, 286, 458, 536, 614]
    for i, y0 in enumerate(y_positions):
        y1 = y0 + 78
        d.rectangle((91, y0, 489, y1 - 1), fill=(42, 42, 42))
        d.line((91, y1 - 1, 489, y1 - 1), fill=(58, 58, 58), width=1)
        paste_avatar(im, (99, y0 + 15, 143, y0 + 59), chr(65 + i), (68, 120, 205))
        d.text((154, y0 + 15), f"客户 {chr(65 + i)}｜产品咨询", font=font(13, True), fill=text)
        d.text((154, y0 + 38), "请问这个产品怎么收费？", font=font(11), fill=muted)
    # Input footer.
    fill_box(d, (489, 782, 1184, 875), dark)
    d.rounded_rectangle((496, 796, 1176, 862), radius=7, outline=(62, 62, 62), width=1, fill=(37, 37, 37))
    d.text((516, 816), "输入客服回复…", font=font(12), fill=muted)
    im.save(path)
    return im


def sanitize_favorites(path: Path, *, dark: bool):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    bg = (30, 30, 30) if dark else (248, 248, 248)
    card = (40, 40, 40) if dark else (255, 255, 255)
    text = (232, 232, 232) if dark else (40, 40, 40)
    muted = (165, 165, 165) if dark else (110, 110, 110)
    outline = (66, 66, 66) if dark else (225, 225, 225)
    fill_box(d, (18, 44, 55, 82), (25, 25, 25) if dark else (232, 232, 232))
    paste_avatar(im, (23, 49, 50, 77), "ME", (56, 128, 220))
    d.rounded_rectangle((70, 46, 282, 72), radius=8, fill=card, outline=outline, width=1)
    d.text((84, 50), "示例收藏搜索", font=font(12), fill=muted)
    starts = [93, 220, 347, 474, 584, 711]
    for i, y0 in enumerate(starts):
        y1 = min(799 if i < 5 else 799, y0 + (121 if i < 2 else (115 if i < 5 else 88)))
        d.rounded_rectangle((340, y0, 1156, y1), radius=7, fill=card, outline=outline, width=1)
        d.rounded_rectangle((354, y0 + 16, 418, y0 + 80), radius=5, fill=(58, 128, 210))
        d.text((370, y0 + 35), "示例", font=font(12, True), fill="white")
        d.text((434, y0 + 20), f"示例收藏记录 {i + 1}", font=font(14, True), fill=text)
        d.text((434, y0 + 48), "标题、正文和来源均已替换为演示内容。", font=font(11), fill=muted)
        d.text((434, y0 + 72), "2026-11-23", font=font(10), fill=muted)
    im.save(path)
    return im


def sanitize_discover(path: Path, *, dark: bool):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    rail = (28, 28, 28) if dark else (232, 232, 232)
    panel = (34, 34, 34) if dark else (255, 255, 255)
    text = (229, 229, 229) if dark else (40, 40, 40)
    muted = (155, 155, 155) if dark else (110, 110, 110)
    line = (62, 62, 62) if dark else (225, 225, 225)
    fill_box(d, (18, 42, 55, 82), rail)
    paste_avatar(im, (23, 48, 50, 76), "ME", (56, 128, 220))
    # Keep the top toolbar (refresh, notifications, Moments entry) untouched.
    top = 82
    fill_box(d, (252, top, 720, 600), panel)
    d.text((278, top + 24), "示例朋友圈", font=font(16, True), fill=text)
    d.text((278, top + 52), "联系人、头像和动态内容均已脱敏", font=font(11), fill=muted)
    d.rounded_rectangle((278, top + 92, 695, top + 185), radius=8, fill=(43, 43, 43) if dark else (246, 246, 246), outline=line, width=1)
    d.text((300, top + 112), "客户 A", font=font(13, True), fill=text)
    d.text((300, top + 139), "这是一条仅用于界面演示的朋友圈内容。", font=font(12), fill=text)
    paste_avatar(im, (278, top + 195, 318, top + 235), "A", (236, 120, 90))
    d.text((332, top + 201), "客户 B", font=font(12, True), fill=text)
    d.text((332, top + 223), "这里是脱敏后的评论区示例。", font=font(11), fill=muted)
    im.save(path)
    return im


def sanitize_moments(path: Path):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    # First image cell in the Moments composer.
    box = (57, 169, 153, 265)
    d.rounded_rectangle(box, radius=2, fill=(226, 231, 240))
    d.rounded_rectangle((70, 184, 140, 236), radius=8, fill=(85, 132, 220))
    d.text((83, 203), "示例图片", font=font(12, True), fill="white")
    im.save(path)
    return im


def main():
    sanitize_chat(SAMPLES / "wechat_chat_light.png", dark=False)
    sanitize_chat(SAMPLES / "wechat_unread_light.png", dark=False)
    sanitize_search(SAMPLES / "wechat_search_dark.png")
    sanitize_favorites(SAMPLES / "wechat_favorites_light.png", dark=False)
    sanitize_favorites(SAMPLES / "wechat_favorites_dark.png", dark=True)
    sanitize_discover(SAMPLES / "wechat_discover_light.png", dark=False)
    sanitize_discover(SAMPLES / "wechat_discover_dark.png", dark=True)
    sanitize_moments(SAMPLES / "wechat_moments_light.png")
    sanitize_moments(SAMPLES / "wechat_moments_dark.png")
    # Refresh thumbnails.
    thumbs = SAMPLES / "thumbs"
    for p in SAMPLES.glob("*.png"):
        im = Image.open(p).convert("RGB")
        im.thumbnail((480, 320), Image.Resampling.LANCZOS)
        im.save(thumbs / f"{p.stem}.jpg", quality=88, optimize=True)
    print("sanitized", len(list(SAMPLES.glob("*.png"))), "sample images")


if __name__ == "__main__":
    main()
