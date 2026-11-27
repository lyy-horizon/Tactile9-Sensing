"""Tactile9 Locator v1.2.4 — online handwriting + one-click DeepSeek recognition.

Drop-in replacement for v1.2.3 viewer.py. The STM32 firmware, trained MLP,
original nine-channel preprocessing and pipeline.py are unchanged.

Important: the *frontend* adds conservative filtering; pipeline.Contact still
controls which predictions can be emitted. It cannot recover suppressed samples.
"""

import base64
import csv
import datetime as dt
import json
import os
import re
import math
import queue
import statistics
import struct
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

from viewer_legacy import GRID, PINS, ports
from pipeline import Engine

from PIL import Image, ImageDraw
import colorsys
from collections import deque

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LETTERS_DIR = DATA_DIR / "letters"
VERSION = "v1.2.4"
RECOGNITION_HISTORY_PATH = DATA_DIR / "recognition_history.json"
# 在这里填入自己的 API Key；不要将填写密钥后的源码公开上传
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

# Starting points to be calibrated with *real* pen-up/pen-down recordings.
# With the supplied trajectory, the predicted depth ranges from ~1.52 to
# ~2.34 mm; a 1.7 mm initial display gate rejects some weak-release points.
DEFAULT_MIN_DEPTH_MM = 1.70
DEFAULT_ON_STRENGTH = 1.50  # max((avg - baseline) / signal_threshold)
DEFAULT_OFF_STRENGTH = 0.70
ON_CONFIRM_FRAMES = 2
OFF_CONFIRM_FRAMES = 3
STALE_RELEASE_SECONDS = 0.60

CSV_EXTRA_FIELDS = ["stroke_id", "character_index", "signal_strength"]


def screen(x, y, width, height):
    """Map physical millimeters to an equal-scale canvas (kept for old tests)."""
    scale = max(1.0, min(width - 90, height - 90) / 24)
    return width / 2 + x * scale, height / 2 - y * scale, scale


def finite_prediction(row):
    try:
        x = float(row["pred_x_mm"])
        y = float(row["pred_y_mm"])
        depth = float(row["pred_depth_mm"])
        if all(map(math.isfinite, (x, y, depth))):
            return x, y, depth
    except (KeyError, TypeError, ValueError):
        pass
    return None


def extract_strength(row, predictor):
    """The same strength metric as inference.Predictor, without re-normalizing."""
    try:
        avgs = [float(row[f"s{i}_avg"]) for i in range(1, 10)]
        if not all(map(math.isfinite, avgs)):
            return None
        strength = float(predictor.strength(avgs))
        return strength if math.isfinite(strength) else None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def depth_tone(depth, low=1.0, high=3.0):
    """A monotone light-blue to dark-blue depth legend, clamped to [low, high].

    Tkinter Canvas has no true per-item alpha channel; outline-only markers and
    very light grid lines keep the plot readable without opaque filled boxes.
    """
    low, high = float(low), float(high)
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        low, high = 1.0, 3.0
    value = (float(depth) - low) / (high - low)
    t = min(1.0, max(0.0, value))
    bright, dark = (191, 225, 247), (12, 68, 135)
    rgb = [round(a+(b-a)*t) for a,b in zip(bright, dark)]
    return '#%02x%02x%02x' % tuple(rgb)


def frame_reading(row, name):
    """Read an existing frame field without inventing missing measurements."""
    try:
        number = float(row.get(name, ''))
        return number if math.isfinite(number) else None
    except (ValueError, TypeError, AttributeError):
        return None


def format_reading(value, digits=1):
    return 'N/A' if value is None else f'{value:.{digits}f}'


class Trajectory:
    """Keep unaltered accepted prediction rows for exporting/debugging."""

    def __init__(self):
        self.rows = []

    def add(self, row):
        if row.get("segment_id") and row.get("contact_state") == "接触中":
            self.rows.append(dict(row))

    def clear(self):
        self.rows.clear()

    def segments(self):
        groups = []
        for row in self.rows:
            key = row["segment_id"]
            if not groups or groups[-1][0] != key:
                groups.append((key, []))
            groups[-1][1].append((row["pred_x_mm"], row["pred_y_mm"]))
        return groups


class PenDetector:
    """Secondary pen state machine applied only to *already emitted* frames.

    UP -> DOWN requires two consecutive strong frames with a valid depth.
    DOWN -> RELEASING stops writing points immediately; brief rebounds resume
    the same stroke. Only three confirmed low-signal frames return to UP.
    Loss of valid predictions for too long closes the stroke and enters LOCKED;
    LOCKED never starts another stroke until low signal is confirmed.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "UP"
        self.pending = []
        self.off_count = 0
        self.last_good = None
        self.release_since = None

    def update(self, row, strength, min_depth, on_strength, off_strength, now):
        """Return (rows_to_accept, events) where events are 'start' or 'end'."""
        pred = finite_prediction(row)
        raw_contact = row.get("contact_state") == "接触中"
        usable = (
            pred is not None and raw_contact and row.get("segment_id")
            and pred[2] >= min_depth
        )
        strong = usable and strength is not None and strength >= on_strength
        maintained = usable and strength is not None and strength > off_strength
        low_signal = strength is not None and strength <= off_strength
        accepted, events = [], []

        if self.state == "UP":
            if strong:
                self.pending.append(dict(row))
                if len(self.pending) >= ON_CONFIRM_FRAMES:
                    self.state = "DOWN"
                    accepted = self.pending[:]
                    self.pending.clear()
                    self.last_good = now
                    events.append("start")
            else:
                self.pending.clear()
            return accepted, events

        if self.state == "DOWN":
            if maintained:
                self.last_good = now
                return [dict(row)], events
            self.state = "RELEASING"
            self.release_since = now
            self.off_count = 1 if low_signal else 0
            if self.off_count >= OFF_CONFIRM_FRAMES:
                self.state = "UP"
                events.append("end")
            return accepted, events

        if self.state == "RELEASING":
            if maintained:
                # This was a short noise dip, not a confirmed lift.
                self.state = "DOWN"
                self.off_count = 0
                self.last_good = now
                self.release_since = None
                return [dict(row)], events
            self.off_count = self.off_count + 1 if low_signal else 0
            if self.off_count >= OFF_CONFIRM_FRAMES:
                self.state = "UP"
                self.release_since = None
                events.append("end")
            elif self.release_since is not None and now - self.release_since >= STALE_RELEASE_SECONDS:
                self.state = "LOCKED"
                events.append("end")
            return accepted, events

        # LOCKED: closed because upstream samples were missing/weak, but never
        # allow a new stroke until truly-low signal is observed three times.
        if self.state == "LOCKED":
            self.off_count = self.off_count + 1 if low_signal else 0
            if self.off_count >= OFF_CONFIRM_FRAMES:
                self.state = "UP"
                self.off_count = 0
            return accepted, events

        return accepted, events

    def time_check(self, now):
        """Return True if a stalled release must be closed without more frames."""
        if self.state == "RELEASING" and self.release_since is not None:
            if now - self.release_since >= STALE_RELEASE_SECONDS:
                self.state = "LOCKED"
                return True
        return False

    def force_end(self):
        was_open = self.state in ("DOWN", "RELEASING")
        self.state = "LOCKED" if was_open else "UP"
        self.pending.clear()
        self.release_since = None
        self.off_count = 0
        return was_open


def distance(a, b):
    return math.hypot(float(a["pred_x_mm"]) - float(b["pred_x_mm"]),
                      float(a["pred_y_mm"]) - float(b["pred_y_mm"]))


def optimize_stroke(raw_rows, spacing_mm=0.35):
    """Remove isolated jumps, smooth locally, then resample *within one stroke*.

    Only visualization/export uses this output; the original accepted samples
    are saved unchanged in stroke_###.csv and trajectory.csv.
    """
    rows = [dict(r) for r in raw_rows if finite_prediction(r) is not None]
    if not rows:
        return []

    # Reject an isolated spike only when both neighbors agree with each other.
    clean = []
    for i, row in enumerate(rows):
        if 0 < i < len(rows) - 1:
            before, after = rows[i - 1], rows[i + 1]
            if (distance(before, row) > 3.5 and distance(row, after) > 3.5
                    and distance(before, after) < 2.0):
                continue
        clean.append(row)

    # Last point can become a weak-release jump toward the trained mean.
    if len(clean) >= 3:
        last, prev = clean[-1], clean[-2]
        try:
            last_strength = float(last.get("signal_strength", 999))
        except (ValueError, TypeError):
            last_strength = 999
        if distance(prev, last) > 3.5 and last_strength < DEFAULT_ON_STRENGTH * 1.3:
            clean.pop()

    if len(clean) == 1:
        return [(float(clean[0]["pred_x_mm"]), float(clean[0]["pred_y_mm"]))]

    # Fixed three-point local smoothing, preserving endpoints and corners.
    coords = [(float(r["pred_x_mm"]), float(r["pred_y_mm"])) for r in clean]
    smoothed = []
    for i, point in enumerate(coords):
        if i == 0 or i == len(coords) - 1:
            smoothed.append(point)
        else:
            a, b, c = coords[i - 1], point, coords[i + 1]
            smoothed.append(((a[0] + 2*b[0] + c[0])/4,
                             (a[1] + 2*b[1] + c[1])/4))

    # Arc-length resampling, with a cap against pathological coordinates.
    output = [smoothed[0]]
    carry = 0.0
    for p0, p1 in zip(smoothed, smoothed[1:]):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        travelled = 0.0
        while travelled + (spacing_mm - carry) <= length + 1e-9:
            travelled += spacing_mm - carry
            ratio = min(1.0, travelled / length)
            output.append((p0[0] + dx*ratio, p0[1] + dy*ratio))
            carry = 0.0
            if len(output) > 20000:
                return output
        carry += length - travelled
    if math.hypot(output[-1][0]-smoothed[-1][0],
                  output[-1][1]-smoothed[-1][1]) > 1e-5:
        output.append(smoothed[-1])
    return output


def make_preview_png(strokes, filename, size=64):
    """Save normalized grayscale PNG, with no Pillow dependency.

    Coordinates are centered and isotropically scaled; each stroke is drawn
    separately, never bridging pen-up gaps.
    """
    coords = [p for stroke in strokes for p in stroke]
    if not coords:
        raise ValueError("没有有效轨迹点，不能生成字母预览")
    side = size * 4  # internal supersampling for smoother line edges
    pixels = bytearray([255]) * (side * side)
    xs, ys = zip(*coords)
    xmid, ymid = (min(xs) + max(xs))/2, (min(ys) + max(ys))/2
    scale = (side - 48) / max(max(xs)-min(xs), max(ys)-min(ys), 1.0)
    brush = max(2, round(side * 0.014))

    def map_point(point):
        return (side/2 + (point[0]-xmid)*scale,
                side/2 - (point[1]-ymid)*scale)

    def stamp(x, y):
        cx, cy = int(round(x)), int(round(y))
        for iy in range(max(0, cy-brush), min(side, cy+brush+1)):
            for ix in range(max(0, cx-brush), min(side, cx+brush+1)):
                if (ix-cx)**2 + (iy-cy)**2 <= brush**2:
                    pixels[iy*side+ix] = 0

    for stroke in strokes:
        if not stroke:
            continue
        mapped = [map_point(point) for point in stroke]
        stamp(*mapped[0])
        for (x0,y0),(x1,y1) in zip(mapped,mapped[1:]):
            steps = max(1, math.ceil(math.hypot(x1-x0,y1-y0)*1.3))
            for j in range(1,steps+1):
                f = j/steps
                stamp(x0+(x1-x0)*f,y0+(y1-y0)*f)

    image_rows = bytearray()
    for y in range(size):
        image_rows.append(0)  # PNG 'None' filter
        for x in range(size):
            total = sum(pixels[(y*4+dy)*side+(x*4+dx)]
                        for dy in range(4) for dx in range(4))
            image_rows.append(round(total/16))

    def png_chunk(kind, content):
        body = kind + content
        return (struct.pack(">I", len(content)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xffffffff))

    png = (b"\x89PNG\r\n\x1a\n"
           + png_chunk(b"IHDR", struct.pack(">IIBBBBB",size,size,8,0,0,0,0))
           + png_chunk(b"IDAT",zlib.compress(bytes(image_rows),6))
           + png_chunk(b"IEND",b""))
    with Path(filename).open("xb") as f:
        f.write(png)

def make_color_preview_png(strokes, filename, size=256):
    """每一笔使用独立颜色，生成高清彩色轨迹 PNG。"""

    coords = [p for stroke in strokes for p in stroke]

    if not coords:
        raise ValueError("没有有效轨迹点")

    # 3倍超采样，提高线条平滑程度
    side = size * 3
    img = Image.new("RGB", (side, side), "white")
    draw = ImageDraw.Draw(img)

    # 所有笔画统一缩放，保持宽高比
    xs, ys = zip(*coords)

    xmid = (min(xs) + max(xs)) / 2
    ymid = (min(ys) + max(ys)) / 2

    span = max(
        max(xs) - min(xs),
        max(ys) - min(ys),
        1.0
    )

    scale = (side * 0.82) / span
    line_width = max(8, int(side * 0.025))

    def map_point(point):
        x, y = point
        return (
            side / 2 + (x - xmid) * scale,
            side / 2 - (y - ymid) * scale
        )

    for i, stroke in enumerate(strokes):

        if not stroke:
            continue

        # 每笔生成不同的主颜色
        hue = (0.58 + i * 0.61803398875) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 0.85, 0.70)
        color = tuple(round(v * 255) for v in rgb)

        points = [map_point(p) for p in stroke]

        # 绘制该笔轨迹
        if len(points) >= 2:
            draw.line(
                points,
                fill=color,
                width=line_width,
                joint="curve"
            )

        # 圆形端点，让笔画连续、平滑
        radius = line_width / 2

        for x, y in points:
            draw.ellipse(
                (
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius
                ),
                fill=color
            )

    # 缩放到256×256
    img = img.resize(
        (size, size),
        Image.Resampling.LANCZOS
    )

    img.save(filename, format="PNG")

def create_numbered_dir(parent, prefix):
    """Atomically reserve a numbered subdirectory; never replace an old run."""
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        folder = parent / f"{prefix}_{index:03d}"
        try:
            folder.mkdir()
            return folder, index
        except FileExistsError:
            index += 1


def export_numbered_csv(parent, prefix, snapshot):
    """Exclusive file creation also protects against simultaneous save clicks."""
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = parent / f"{prefix}_{index:03d}.csv"
        try:
            with path.open("x",newline="",encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f,fieldnames=list(snapshot[0].keys()))
                writer.writeheader()
                writer.writerows(snapshot)
            return path
        except FileExistsError:
            index += 1


def save_character(folder, strokes, settings, index):
    """Save independent original stroke CSVs and optimized rendered preview."""
    if not strokes or not any(strokes):
        raise ValueError("字母中没有可保存的点")
    optimized = [optimize_stroke(s) for s in strokes]
    raw_fields = list(strokes[0][0].keys())
    complete_rows = []
    for stroke_number, rows in enumerate(strokes,1):
        with (folder/f"stroke_{stroke_number:03d}.csv").open("x",newline="",encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file,fieldnames=raw_fields)
            writer.writeheader()
            writer.writerows(rows)
        complete_rows.extend(rows)

    with (folder/"trajectory.csv").open("x",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file,fieldnames=raw_fields)
        writer.writeheader()
        writer.writerows(complete_rows)

    with (folder/"optimized_trajectory.csv").open("x",newline="",encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["stroke_id","point_index","x_mm","y_mm"])
        for stroke_number, points in enumerate(optimized,1):
            for j,(x,y) in enumerate(points,1):
                writer.writerow([stroke_number,j,x,y])

    make_preview_png(optimized,folder/"preview.png")

    make_color_preview_png(
        optimized,
        folder / "preview_color.png"
    )
    info = {
        "version": VERSION, "character_index": index,
        "stroke_count": len(strokes), "raw_point_count": len(complete_rows),
        "optimized_point_count": sum(map(len,optimized)),
        "settings": settings,
        "note": "depth is MLP-estimated displacement, not an independent contact measurement",
    }
    with (folder/"metadata.json").open("x",encoding="utf-8") as file:
        json.dump(info,file,ensure_ascii=False,indent=2)




DEFAULT_RECOGNITION_PROMPT = """
【任务】
请识别图片中的手写轨迹，判断它属于26个大写英文字母中的哪一个。

【核心规则】

1. 按颜色拆笔画：每一种主要线条颜色对应独立的一笔。
   注意抗锯齿可能产生浅色边缘，不应将这些颜色变化误判为新笔画。
   不同颜色表示不同笔画；不同笔画之间仍可能接触、
   相交或共同围成闭合区域，不要凭空补画连接线。
2. 忽略抖动：忽略线条边缘的弯弯绕绕和不规则毛刺，
   重点观察整体骨架走势。
3. 全局视角：不要只看局部，
   要将所有笔画组合起来判断整体构成什么字母。
4. 特别区分 R 和 K：
   R 通常由左侧竖线、右上方闭合或近似闭合的圈，
   以及向右下方伸出的斜腿组成。
   上方的圈可以由不同颜色的笔画共同围成，
   不要求由同一笔完成；允许因定位误差或抬笔造成小缺口。
   K 通常由左侧竖线和向右上、右下伸出的两条斜线组成，
   右侧呈开放的分叉结构，上半部没有围成圈的轮廓。
   判断时重点观察：右上方线条是否向外绕行，
   再返回左侧竖线附近，形成包围空白区域的环状结构。
   不要把抖动产生的小圈或偶然交叉当作 R 的上半圈，
   也不要仅因 R 的圈存在小缺口就将它判为 K。

【强制验证步骤】

1. 首先判断图片中有几种笔画颜色，
   分别对应几笔。
   如果图片是单色的，则根据几何形状判断。

2. 根据笔画总数进行首轮筛选。
   例如：
   E通常4笔（1竖+3横）；
   F通常3笔（1竖+2横）；
   D通常2笔（1竖+1半圆）；
   O和J通常可以1笔完成；
   H通常3笔（2竖+1横）。
   这些只是常见写法，不是绝对规则。

3. 结合笔画数量、整体形状、
   线条之间的相对位置与连接关系，
   判断最可能的字母，并给出理由。

【输出要求】

请先在内部完成上述分析，再只返回JSON格式：

{"label":"H"}

其中label必须为A-Z的大写字母，
即使形状不标准，也必须从 A-Z 中选出最可能的一个字母。
禁止返回 UNKNOWN、空字符串、Markdown 或其他文字。
"""


def parse_deepseek_letter(content):
    """Strictly return A-Z, never add UNKNOWN to the recognized text."""
    if isinstance(content, list):
        content = ''.join(str(item.get('text','')) for item in content
                          if isinstance(item, dict))
    text = str(content or '').strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, flags=re.I | re.S)
    if fence:
        text = fence.group(1).strip()
    answer = ''
    try:
        obj = json.loads(text)
        answer = str(obj.get('label', '')) if isinstance(obj, dict) else str(obj)
    except (ValueError, TypeError):
        answer = text
    answer = answer.strip().upper()
    if len(answer) == 1 and answer in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        return answer
    raise ValueError('模型未返回有效 A-Z 字母（可能为空、UNKNOWN 或格式错误）')


def call_deepseek_vision(png_path, api_key, user_prompt, model=DEEPSEEK_MODEL,
                         timeout=60, retries=2):
    """Force a best-effort letter classification; never fabricate local predictions.

    The official DeepSeek API defaults to thinking mode. With 80 max_tokens,
    reasoning can exhaust the budget and yield empty final content. For this
    narrow classification task we explicitly disable thinking.
    """
    if not api_key:
        raise ValueError('尚未设置 DeepSeek API Key')
    data = Path(png_path).read_bytes()
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('输入不是有效 PNG')
    if len(data) > 32 * 1024 * 1024:
        raise ValueError('图片过大')
    encoded = base64.b64encode(data).decode('ascii')
    full_prompt = (
        user_prompt.strip() + '\n\n最终必须给出一个最可能的 A-Z 英文字母。'
        '不要返回 UNKNOWN、空字符串或解释；即使有歧义，也必须选择最可能的一个。'
        '只返回 JSON，例如 {"label":"H"}。'
    )
    request_data = {
        'model': model,
        'thinking': {'type': 'disabled'},
        'temperature': 0,
        'max_tokens': 512,
        'stream': False,
        'messages': [
            {'role':'system','content': (
                'You are classifying one handwritten uppercase Latin letter. '
                'Analyze all colored strokes as one character. '
                'Your final answer MUST be exactly one JSON object '
                '{"label":"A"} where A is replaced by your single best guess A-Z. '
                'Never answer UNKNOWN or leave the label blank.'
            )},
            {'role':'user','content': [
                {'type':'text','text':full_prompt},
                {'type':'image_url','image_url':{
                    'url':'data:image/png;base64,'+encoded, 'detail':'original'
                }},
            ]},
        ],
    }
    body = json.dumps(request_data, ensure_ascii=False).encode('utf-8')
    for attempt in range(retries+1):
        request = urllib.request.Request(
            DEEPSEEK_URL, data=body, method='POST',
            headers={'Authorization':f'Bearer {api_key}',
                     'Content-Type':'application/json'}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode('utf-8'))
            choice = payload['choices'][0]
            message = choice.get('message') or {}
            if message.get('refusal'):
                raise ValueError('DeepSeek 拒绝处理图片')
            raw = message.get('content')
            try:
                return parse_deepseek_letter(raw)
            except ValueError:
                if attempt == retries:
                    finish = choice.get('finish_reason','unknown')
                    raise RuntimeError(
                        f'API 未返回可解析的 A-Z 字母（finish_reason={finish}）。'
                        '可检查模型是否支持图像、响应是否为空或提示词是否冲突。'
                    ) from None
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(f'DeepSeek HTTP {exc.code}；检查模型、请求限额或余额') from None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError('网络连接或 API 响应超时') from exc
        except (KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
            if attempt == retries:
                raise RuntimeError('DeepSeek 返回的数据结构异常') from exc
        time.sleep(min(4.0, 1.0*(2**attempt)))
    raise RuntimeError('DeepSeek 请求失败')


def load_recognition_history(path):
    """Only use data from this app's own history file; ignore malformed rows."""
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return []
    if not isinstance(rows, list):
        return []
    output = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        letter = str(row.get("letter", "")).upper()
        if len(letter) == 1 and letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            output.append({
                "folder": str(row.get("folder", "")),
                "letter": letter,
                "prediction": str(row.get("prediction", "")),
                "model": str(row.get("model", DEEPSEEK_MODEL)),
                "time": str(row.get("time", "")),
                "corrected": bool(row.get("corrected", False)),
            })
    return output


def save_recognition_history(path, rows):
    """Atomically replace local history; no API Key or raw request is saved."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_character_prediction(folder, label, model):
    """Prediction is not ground truth. Do not put it in metadata.true_label."""
    path = Path(folder) / "recognition_prediction.json"
    info = {"predicted_label": label, "model": model,
            "recognized_at": dt.datetime.now().isoformat(timespec="seconds")}
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_manual_ground_truth(folder, letter):
    """Store human correction for future local-model training, not DeepSeek tuning."""
    path = Path(folder) / "metadata.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("字母 metadata.json 格式无效")
    obj["true_label"] = letter
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

class App:
    def __init__(self, root):
        self.root = root
        root.title("Tactile9 Locator v1.2.4 | 手写笔画 + DeepSeek 识别")
        root.geometry("1410x930")
        root.minsize(1100,740)
        DATA_DIR.mkdir(parents=True,exist_ok=True)

        self.predictor = None
        self.engine = None
        self.serial_session = 0
        self.load_events = queue.Queue()
        self.trajectory = Trajectory()
        self.pen = PenDetector()
        self.active_stroke = None
        self.char_strokes = []
        self.current_char_id = 1
        self.stroke_number = 0
        self.last_pen_up = None
        self.last_frame_time = None
        self.last_saved = ""
        self.active_run_id = ""
        # Do not persist API Key. The local recognized text is persisted.
        self.recognition_rows = load_recognition_history(RECOGNITION_HISTORY_PATH)
        self.recognition_busy = False
        self.recognition_target = None
        self.latest_character_folder = None
        self.saving_character_folders = set()

        self.window = tk.StringVar(value="5")
        self.probe_diameter_mm = tk.StringVar(value="0.8")
        self.depth_min = tk.StringVar(value=str(DEFAULT_MIN_DEPTH_MM))
        self.on_strength = tk.StringVar(value=str(DEFAULT_ON_STRENGTH))
        self.off_strength = tk.StringVar(value=str(DEFAULT_OFF_STRENGTH))
        self.char_timeout = tk.StringVar(value="1.0")
        self.optimized_display = tk.BooleanVar(value=True)
        self.auto_record = tk.BooleanVar(value=True)
        self.display_mode = tk.StringVar(value="字母识别模式")
        self.raw_depth_low = tk.StringVar(value="1.0")
        self.raw_depth_high = tk.StringVar(value="3.0")
        self.raw_history = deque(maxlen=600)
        self.raw_last_row = None
        self.raw_detail = tk.StringVar(value="坐标 X N/A  Y N/A  深度 N/A | 等待采样")
        self.ds_api_key = tk.StringVar(value=DEEPSEEK_API_KEY)
        self.ds_model = tk.StringVar(value=DEEPSEEK_MODEL)
        self.ds_prompt = tk.StringVar(value=DEFAULT_RECOGNITION_PROMPT)
        self.ds_status = tk.StringVar(value="先写字母，再点击识别；API Key 可在源码顶部配置默认值。")

        self.status = tk.StringVar(value="后台加载模型中…")
        self.coords = tk.StringVar(value="X —   Y —   depth — mm")
        self.metrics = tk.StringVar(value="")
        self.pen_text = tk.StringVar(value="PEN UP · 第 1 个字母 / 0 笔")
        self.model_text = tk.StringVar(value="tactile_full_v13_seed42.pt / CPU")
        self.record_text = tk.StringVar(value="开始记录")

        modebar = ttk.Frame(root, padding=(12, 8, 12, 0))
        modebar.pack(fill="x")
        ttk.Label(modebar, text="显示模式：", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
        ttk.Radiobutton(modebar, text="原始数据模式", value="原始数据模式",
                        variable=self.display_mode, command=self.change_display_mode).pack(side="left", padx=(6, 18))
        ttk.Radiobutton(modebar, text="字母识别模式", value="字母识别模式",
                        variable=self.display_mode, command=self.change_display_mode).pack(side="left", padx=6)
        ttk.Label(modebar, text="切换仅改变显示，不断开串口、不清除已记录数据",
                  foreground="#626b78").pack(side="left", padx=24)

        main = ttk.Frame(root,padding=12)
        main.pack(fill="both",expand=True)
        left = ttk.Frame(main)
        left.pack(side="left",fill="y")
        self.values = {}
        for position,channel in enumerate(GRID):
            panel = ttk.LabelFrame(left,text=f"S{channel+1} / {PINS[channel]}",padding=10)
            panel.grid(row=position//3,column=position%3,padx=4,pady=5)
            value = tk.StringVar(value="原始 —\n平均 —")
            self.values[channel] = value
            ttk.Label(panel,textvariable=value,font=("Consolas",13),width=15).pack()
        ttk.Label(left,text="通道顺序沿用原系统，不改变模型输入。",wraplength=430).grid(row=3,column=0,columnspan=3,pady=8)
        ttk.Label(left,textvariable=self.status,wraplength=430).grid(row=4,column=0,columnspan=3,pady=7)
        ttk.Label(left,textvariable=self.metrics).grid(row=5,column=0,columnspan=3,pady=8)
        ttk.Label(left,text="深度为模型预测值；接触门槛需使用真实抬笔数据校准。",wraplength=430).grid(row=6,column=0,columnspan=3,pady=6)

        # Recognition result area uses the otherwise empty left-hand space.
        result_panel = ttk.LabelFrame(left, text="已经识别的字母（可复制）", padding=8)
        result_panel.grid(row=7,column=0,columnspan=3,sticky="ew",pady=(8,3))
        self.result_panel = result_panel
        result_text_area = ttk.Frame(result_panel)
        result_text_area.pack(fill="x")
        self.recognition_text = tk.Text(result_text_area,height=4,width=46,wrap="char",
                                        font=("Consolas",20),state="disabled")
        result_scroll = ttk.Scrollbar(result_text_area,orient="vertical",
                                      command=self.recognition_text.yview)
        self.recognition_text.configure(yscrollcommand=result_scroll.set)
        self.recognition_text.pack(side="left",fill="both",expand=True)
        result_scroll.pack(side="right",fill="y")
        result_actions = ttk.Frame(result_panel)
        result_actions.pack(fill="x",pady=(5,1))
        ttk.Button(result_actions,text="更正最后一个",command=self.correct_last_letter).pack(side="left",padx=2)
        ttk.Button(result_actions,text="人工补录",command=self.manual_label_latest).pack(side="left",padx=2)
        ttk.Button(result_actions,text="撤销最后一个",command=self.undo_last_letter).pack(side="left",padx=2)
        ttk.Button(result_actions,text="清空文字",command=self.clear_recognized_letters).pack(side="left",padx=2)
        self.refresh_recognition_text()

        right = ttk.Frame(main)
        right.pack(side="right",fill="both",expand=True,padx=(12,0))
        ttk.Label(right,textvariable=self.coords,font=("Consolas",16)).pack(anchor="w")
        ttk.Label(right,textvariable=self.pen_text,font=("Microsoft YaHei UI",12,"bold")).pack(anchor="w",pady=6)

        self.letter_controls = ttk.Frame(right)
        self.letter_controls.pack(fill="x")
        self.raw_controls = ttk.Frame(right)

        options = ttk.Frame(self.letter_controls)
        options.pack(fill="x",pady=4)
        ttk.Label(options,text="平均帧").pack(side="left")
        box = ttk.Combobox(options,textvariable=self.window,values=["3","5","10"],state="readonly",width=4)
        box.pack(side="left",padx=4)
        box.bind("<<ComboboxSelected>>",self.change_window)
        ttk.Label(options,text="最小深度 mm").pack(side="left",padx=(10,2))
        ttk.Entry(options,textvariable=self.depth_min,width=6).pack(side="left")
        ttk.Label(options,text="落笔强度").pack(side="left",padx=(10,2))
        ttk.Entry(options,textvariable=self.on_strength,width=6).pack(side="left")
        ttk.Label(options,text="抬笔强度").pack(side="left",padx=(10,2))
        ttk.Entry(options,textvariable=self.off_strength,width=6).pack(side="left")

        options2 = ttk.Frame(self.letter_controls)
        options2.pack(fill="x",pady=4)
        ttk.Label(options2,text="字母结束静默秒数").pack(side="left")
        ttk.Entry(options2,textvariable=self.char_timeout,width=6).pack(side="left",padx=4)
        ttk.Label(options2,text="笔头直径 mm").pack(side="left",padx=(10,2))
        ttk.Entry(options2,textvariable=self.probe_diameter_mm,width=6).pack(side="left")
        ttk.Checkbutton(options2,text="优化显示",variable=self.optimized_display,command=self.draw).pack(side="left",padx=8)
        ttk.Button(options2,text="结束当前字母",command=self.end_character).pack(side="left",padx=4)

        # The button works with an active character OR the latest autosaved one.
        ds_options = ttk.LabelFrame(self.letter_controls,text="DeepSeek 视觉识别（每次点击识别一个字母）",padding=(7,5))
        ds_options.pack(fill="x",pady=(2,4))
        ds_line = ttk.Frame(ds_options)
        ds_line.pack(fill="x")
        ttk.Label(ds_line,text="API Key").pack(side="left")
        ttk.Entry(ds_line,textvariable=self.ds_api_key,width=21,show="*").pack(side="left",padx=4)
        ttk.Label(ds_line,text="模型").pack(side="left",padx=(8,2))
        ttk.Entry(ds_line,textvariable=self.ds_model,width=16).pack(side="left")
        self.recognize_button = ttk.Button(ds_line,text="识别当前字母",command=self.recognize_current_letter)
        self.recognize_button.pack(side="left",padx=(10,2))
        prompt_line = ttk.Frame(ds_options)
        prompt_line.pack(fill="x",pady=(4,0))
        ttk.Label(prompt_line,text="提示词").pack(side="left")
        ttk.Entry(prompt_line,textvariable=self.ds_prompt).pack(side="left",fill="x",expand=True,padx=4)
        ttk.Label(ds_options,textvariable=self.ds_status,wraplength=760,foreground="#555555").pack(anchor="w",pady=(3,0))

        raw_header = ttk.LabelFrame(self.raw_controls, text="实时定位与深度可视化", padding=8)
        raw_header.pack(fill="x", pady=(2, 4))
        ttk.Label(raw_header, textvariable=self.raw_detail,
                  font=("Consolas", 13)).pack(anchor="w", pady=(0,4))
        depth_row = ttk.Frame(raw_header)
        depth_row.pack(fill="x")
        ttk.Label(depth_row, text="深度色标范围 mm：").pack(side="left")
        ttk.Entry(depth_row, textvariable=self.raw_depth_low, width=6).pack(side="left")
        ttk.Label(depth_row, text=" ～ ").pack(side="left")
        ttk.Entry(depth_row, textvariable=self.raw_depth_high, width=6).pack(side="left")
        ttk.Button(depth_row, text="更新色标", command=self.draw).pack(side="left", padx=8)
        ttk.Label(raw_header, text="浅蓝＝低深度，深蓝＝高深度；圈线不填充，避免覆盖坐标网格。",
                  foreground="#555555").pack(anchor="w", pady=(4,0))
        self.depth_legend = tk.Canvas(raw_header, height=28, bg="white", highlightthickness=0)
        self.depth_legend.pack(fill="x")
        self.depth_legend.bind('<Configure>', lambda _e: self.draw_depth_legend())

        self.canvas = tk.Canvas(right,bg="white")
        self.canvas.pack(fill="both",expand=True,pady=8)
        self.canvas.bind("<Configure>",lambda _e:self.draw())
        ttk.Label(right,text="等比例 X/Y 坐标，虚线框 ±9.6 mm；不同笔画不连接；归档时生成 64×64 预览 PNG。",wraplength=760).pack()

        foot = ttk.Frame(root,padding=12)
        foot.pack(fill="x")
        self.port = ttk.Combobox(foot,values=ports(),state="readonly",width=9)
        self.port.pack(side="left")
        ttk.Button(foot,text="刷新端口",command=self.refresh_ports).pack(side="left",padx=4)
        self.connect_button = ttk.Button(foot,text="连接",command=self.toggle)
        self.connect_button.pack(side="left",padx=4)
        ttk.Checkbutton(foot,text="连接后自动记录原始数据",variable=self.auto_record).pack(side="left",padx=5)
        ttk.Button(foot,textvariable=self.record_text,command=self.record).pack(side="left",padx=5)
        ttk.Button(foot,text="清空轨迹",command=self.clear).pack(side="left",padx=5)
        ttk.Button(foot,text="保存轨迹 CSV",command=self.save).pack(side="left",padx=5)
        ttk.Label(root,textvariable=self.model_text).pack(fill="x",padx=12,pady=(0,8))

        self.change_display_mode()
        threading.Thread(target=self.load,daemon=True).start()
        self.tick_id = root.after(50,self.tick)
        root.protocol("WM_DELETE_WINDOW",self.close)

    def change_display_mode(self):
        """UI-only switch: never touch the engine, pen detector, or saved data."""
        if self.display_mode.get() == "原始数据模式":
            self.result_panel.grid_remove()
            self.letter_controls.pack_forget()
            self.raw_controls.pack(before=self.canvas, fill="x")
            self.draw_depth_legend()
        else:
            self.raw_controls.pack_forget()
            self.result_panel.grid()
            self.letter_controls.pack(before=self.canvas, fill="x")
        # Make only the raw-data plot background transparent on Windows.
        if self.root.tk.call("tk", "windowingsystem") == "win32":
            self.root.wm_attributes("-transparentcolor", "#ff00fe")
            self.canvas.configure(bg="#ff00fe" if self.display_mode.get() == "原始数据模式" else "white")
        self.update_raw_detail()
        self.draw()

    def raw_depth_range(self):
        try:
            low = float(self.raw_depth_low.get())
            high = float(self.raw_depth_high.get())
            if math.isfinite(low) and math.isfinite(high) and high > low:
                return low, high
        except ValueError:
            pass
        return 1.0, 3.0

    def update_raw_detail(self):
        row = self.raw_last_row or {}
        x = frame_reading(row, "pred_x_mm")
        y = frame_reading(row, "pred_y_mm")
        depth = frame_reading(row, "pred_depth_mm")
        state = row.get("contact_state", "N/A")
        self.raw_detail.set(
            f"X {format_reading(x,2)} mm | Y {format_reading(y,2)} mm | "
            f"深度 {format_reading(depth,2)} mm | 上游 {state}"
        )

    def draw_depth_legend(self):
        if not hasattr(self, 'depth_legend'):
            return
        c = self.depth_legend
        c.delete('all')
        w = max(1, c.winfo_width())
        low, high = self.raw_depth_range()
        left, right = 12, max(13, w-12)
        for i in range(50):
            x0 = left + (right-left)*i/50
            x1 = left + (right-left)*(i+1)/50 + 1
            c.create_rectangle(x0,3,x1,15,outline='',
                               fill=depth_tone(low+(high-low)*i/49,low,high))
        c.create_text(left,23,text=f"{low:g} mm",anchor="w",fill="#555")
        c.create_text(right,23,text=f"{high:g} mm",anchor="e",fill="#555")

    def draw_raw_data(self, width, height):
        canvas = self.canvas
        low, high = self.raw_depth_range()
        # Only pixels based on actually observed model outputs are rendered.
        for x,y,depth in list(self.raw_history)[-400:]:
            px,py,scale = screen(x,y,width,height)
            radius = max(2.5, 0.12*scale)
            color = depth_tone(depth,low,high)
            canvas.create_oval(px-radius,py-radius,px+radius,py+radius,
                               fill=color,outline="")
        row = self.raw_last_row or {}
        pred = finite_prediction(row)
        if pred is None:
            canvas.create_text(width/2, height/2, text="当前无有效模型预测位置",
                               fill="#777",font=("Microsoft YaHei UI",11))
            return
        x,y,depth = pred
        px,py,scale = screen(x,y,width,height)
        radius = max(7,scale*0.45)
        color = depth_tone(depth,low,high)
        # Transparent ring (no fill) rather than a solid opaque position marker.
        canvas.create_oval(px-radius,py-radius,px+radius,py+radius,
                           outline=color, width=3, fill="")
        canvas.create_line(px-radius-5,py,px-radius+1,py,fill=color)
        canvas.create_line(px+radius-1,py,px+radius+5,py,fill=color)
        canvas.create_text(px,py-radius-12,text=f"{depth:.2f} mm",
                           fill=color,font=("Consolas",10))

    def read_settings(self):
        """Read Tk variables only from main thread, rejecting invalid input."""
        def val(var,low,high,label):
            try:
                value = float(var.get())
            except ValueError as exc:
                raise ValueError(f"{label}必须是数字") from exc
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{label}范围为 {low}～{high}")
            return value
        depth = val(self.depth_min,0,10,"最小深度")
        on = val(self.on_strength,1.0,20,"落笔强度")
        off = val(self.off_strength,0.1,0.99,"抬笔强度")
        idle = val(self.char_timeout,0.2,10,"字母结束静默秒数")
        diameter = val(self.probe_diameter_mm,0,20,"笔头直径")
        if off >= on:
            raise ValueError("抬笔强度应小于落笔强度")
        return {"depth_min_mm":depth,"on_strength":on,"off_strength":off,
                "idle_seconds":idle,"diameter_mm":diameter}

    def load(self):
        try:
            from inference import Predictor
            self.load_events.put(("ok",Predictor(ROOT.parent/"training"/"outputs"/"full_v13"/"run_20261121_133705_054016"/"tactile_full_v13_seed42.pt")))
        except Exception as exc:
            self.load_events.put(("error",f"模型加载失败：{exc}"))

    def refresh_ports(self):
        try:
            self.port.configure(values=ports())
        except Exception as exc:
            self.status.set("端口刷新失败："+str(exc))

    def toggle(self):
        if self.engine and self.engine.alive():
            self.engine.disconnect()
            return
        if not self.predictor:
            messagebox.showerror("模型未就绪",self.status.get())
            return
        if not self.port.get():
            messagebox.showinfo("选择端口","请选择 STM32 的 COM 端口")
            return
        try:
            self.read_settings()
        except ValueError as exc:
            messagebox.showerror("参数错误",str(exc))
            return
        self.serial_session += 1
        self.raw_history.clear()
        self.raw_last_row = None
        self.update_raw_detail()
        self.pen.reset()
        self.engine = Engine(self.predictor)
        self.engine.commands.put(("window",int(self.window.get())))
        if self.auto_record.get():
            DATA_DIR.mkdir(parents=True,exist_ok=True)
            self.engine.commands.put(("record",DATA_DIR))
        self.engine.start(self.port.get())
        self.connect_button.configure(text="断开")
        self.status.set("连接中…")

    def change_window(self,event=None):
        if self.pen.force_end():
            self.finish_stroke()
        self.last_pen_up = time.monotonic() if self.char_strokes else None
        if self.engine and self.engine.alive():
            self.engine.commands.put(("window",int(self.window.get())))
        self.coords.set("平均窗口切换：重新填充后预测")
        self.update_pen_label()

    def record(self):
        if not self.engine or not self.engine.alive():
            messagebox.showinfo("未连接","请先连接设备")
            return
        DATA_DIR.mkdir(parents=True,exist_ok=True)
        self.engine.commands.put(("record",DATA_DIR))

    def start_stroke(self):
        if self.active_stroke is not None:
            return
        self.stroke_number += 1
        self.active_stroke = []
        self.char_strokes.append(self.active_stroke)
        self.last_pen_up = None

    def finish_stroke(self):
        if self.active_stroke is not None:
            if not self.active_stroke:
                self.char_strokes.pop()
                self.stroke_number = max(0,self.stroke_number-1)
            self.active_stroke = None
            self.last_pen_up = time.monotonic()

    def reset_letter(self):
        self.pen.reset()
        self.active_stroke = None
        self.char_strokes = []
        self.stroke_number = 0
        self.last_pen_up = None
        self.update_pen_label()

    def end_character(self,automatic=False):
        if self.pen.force_end():
            self.finish_stroke()
        if not self.char_strokes or not any(self.char_strokes):
            self.last_pen_up = None
            return
        try:
            settings = self.read_settings()
            folder,index = create_numbered_dir(LETTERS_DIR,"char")
        except (OSError,ValueError) as exc:
            self.status.set("字母保存失败："+str(exc))
            return None
        self.latest_character_folder = folder
        self.saving_character_folders.add(str(folder))
        strokes = [[dict(r) for r in s] for s in self.char_strokes if s]
        self.char_strokes = []
        self.active_stroke = None
        self.last_pen_up = None
        self.stroke_number = 0
        self.current_char_id += 1
        self.update_pen_label()

        def work():
            try:
                save_character(folder,strokes,settings,index)
                self.load_events.put(("char_saved",str(folder)))
            except Exception as exc:
                self.load_events.put(("char_save_error",{"folder":str(folder),"error":str(exc)}))
        threading.Thread(target=work,daemon=False).start()
        self.status.set(("自动" if automatic else "手动")+"结束字母，正在保存："+folder.name)
        return folder

    def refresh_recognition_text(self):
        """Display every recognized letter, in append order, on the Tk thread."""
        if not hasattr(self, "recognition_text"):
            return
        text = "".join(entry["letter"] for entry in self.recognition_rows)
        self.recognition_text.configure(state="normal")
        self.recognition_text.delete("1.0", "end")
        self.recognition_text.insert("1.0", text)
        self.recognition_text.see("end")
        self.recognition_text.configure(state="disabled")

    def persist_recognition_history(self):
        try:
            save_recognition_history(RECOGNITION_HISTORY_PATH,self.recognition_rows)
        except OSError as exc:
            self.ds_status.set("识别文字已显示，但写入历史文件失败："+str(exc))

    def recognize_current_letter(self):
        """One click finalizes current letter or uses the most recently saved one."""
        if self.recognition_busy:
            return
        api_key = self.ds_api_key.get().strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            messagebox.showinfo("缺少 API Key", "请在上方输入 DeepSeek API Key，或设置 DEEPSEEK_API_KEY 环境变量。")
            return
        model = self.ds_model.get().strip()
        prompt = self.ds_prompt.get().strip()
        if not model or not prompt:
            messagebox.showerror("参数错误", "模型和提示词不能为空")
            return
        if self.char_strokes and any(self.char_strokes):
            folder = self.end_character()
            if folder is None:
                return
        else:
            folder = self.latest_character_folder
            if folder is None:
                # Also permit a restart followed by recognition of the latest saved image.
                candidates = sorted(LETTERS_DIR.glob("char_*/preview.png"),
                                    key=lambda p: p.stat().st_mtime)
                folder = candidates[-1].parent if candidates else None
        if folder is None:
            messagebox.showinfo("没有字母", "先连接 STM32 写一个字母，并抬笔；或者手动结束当前字母。")
            return
        self.recognition_busy = True
        self.recognition_target = str(folder)
        self.recognition_request = {"key":api_key,"model":model,"prompt":prompt}
        self.recognize_button.configure(state="disabled")
        if str(folder) in self.saving_character_folders:
            self.ds_status.set(f"{folder.name} 正在生成预览图，保存后立即识别…")
        elif (folder / "preview.png").is_file():
            self.start_deepseek_request(folder)
        else:
            self.finish_recognition_error("找不到该字母的 preview.png 文件")

    def start_deepseek_request(self, folder):
        """优先发送彩色轨迹图给 DeepSeek。"""

        request = self.recognition_request

        self.ds_status.set(
            f"正在识别 {folder.name}，请求已在后台发送…"
        )

        # 优先使用彩色图
        image_file = folder / "preview_color.png"

        # 兼容旧版本保存的黑白图
        if not image_file.is_file():
            image_file = folder / "preview.png"

        def work():
            try:
                label = call_deepseek_vision(
                    image_file,
                    request["key"],
                    request["prompt"],
                    model=request["model"]
                )

                self.load_events.put((
                    "recognition_ok",
                    {
                        "folder": str(folder),
                        "label": label,
                        "model": request["model"]
                    }
                ))

            except Exception as exc:
                self.load_events.put(
                    ("recognition_error", str(exc))
                )

        threading.Thread(
            target=work,
            daemon=True
        ).start()


    def finish_recognition_error(self, text):
        self.recognition_busy = False
        self.recognition_target = None
        self.recognition_request = None
        self.recognize_button.configure(state="normal")
        self.ds_status.set("识别失败："+text)

    def handle_recognition_success(self, response):
        self.recognition_busy = False
        self.recognition_target = None
        self.recognition_request = None
        self.recognize_button.configure(state="normal")
        folder = response["folder"]
        letter = response["label"]
        if letter == "UNKNOWN":
            self.ds_status.set(f"{Path(folder).name} 识别结果 UNKNOWN，未添加到字母文本。")
            return
        old_row = next((r for r in self.recognition_rows if r["folder"] == folder),None)
        if old_row:
            # Re-recognizing an already displayed character replaces that entry.
            old_row.update(letter=letter,prediction=letter,model=response["model"],
                           time=dt.datetime.now().isoformat(timespec="seconds"),corrected=False)
            action = "已更新"
        else:
            self.recognition_rows.append({
                "folder":folder,"letter":letter,"prediction":letter,
                "model":response["model"],
                "time":dt.datetime.now().isoformat(timespec="seconds"),
                "corrected":False,
            })
            action = "已追加"
        self.refresh_recognition_text()
        self.persist_recognition_history()
        self.ds_status.set(f"{Path(folder).name} → {letter}（{action}，共 {len(self.recognition_rows)} 字母）")
        # Save prediction separately from the independently labeled ground truth.
        try:
            save_character_prediction(folder,letter,response["model"])
        except (OSError,ValueError) as exc:
            self.ds_status.set(f"字母 {letter} 已显示，但保存识别元数据失败：{exc}")

    def correct_last_letter(self):
        if not self.recognition_rows:
            messagebox.showinfo("无字母", "目前还没有识别的字母")
            return
        last = self.recognition_rows[-1]
        answer = simpledialog.askstring("人工更正", "请输入人工确认的真实字母（A-Z）：",
                                       initialvalue=last["letter"],parent=self.root)
        if answer is None:
            return
        answer = answer.strip().upper()
        if len(answer) != 1 or answer not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            messagebox.showerror("无效标签", "必须填写一个 A-Z 英文字母")
            return
        folder = last.get("folder", "")
        try:
            if not folder:
                raise ValueError("该条记录没有来源文件夹")
            save_manual_ground_truth(folder,answer)
        except (OSError,ValueError,json.JSONDecodeError) as exc:
            messagebox.showerror("保存失败", f"人工标签未保存：{exc}")
            return
        last["letter"] = answer
        last["corrected"] = True
        self.refresh_recognition_text()
        self.persist_recognition_history()
        self.ds_status.set(f"人工确认：{Path(folder).name} = {answer}；真实标签已保存到 metadata.json")

    def manual_label_latest(self):
        """Add a human-confirmed letter even if DeepSeek returned UNKNOWN/failed."""
        if self.recognition_busy:
            messagebox.showinfo("正在识别", "请先完成当前 DeepSeek 识别")
            return
        folder = self.latest_character_folder
        if folder is None:
            candidates = sorted(LETTERS_DIR.glob("char_*/metadata.json"),
                                key=lambda p: p.stat().st_mtime)
            folder = candidates[-1].parent if candidates else None
        if folder is None or not (folder / "metadata.json").is_file():
            messagebox.showinfo("没有已保存的字母", "请先结束并保存当前字母，再人工补录。")
            return
        answer = simpledialog.askstring("人工补录", f"请输入 {folder.name} 的真实英文字母（A-Z）：",
                                       parent=self.root)
        if answer is None:
            return
        letter = answer.strip().upper()
        if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            messagebox.showerror("无效标签", "必须填写一个 A-Z 英文字母")
            return
        try:
            save_manual_ground_truth(folder,letter)
        except (OSError,ValueError,json.JSONDecodeError) as exc:
            messagebox.showerror("保存失败", f"人工标签未保存：{exc}")
            return
        folder_name = str(folder)
        existing = next((r for r in self.recognition_rows if r["folder"] == folder_name),None)
        if existing:
            existing.update(letter=letter,corrected=True)
        else:
            self.recognition_rows.append({
                "folder":folder_name,"letter":letter,"prediction":"",
                "model":"manual","time":dt.datetime.now().isoformat(timespec="seconds"),
                "corrected":True,
            })
        self.refresh_recognition_text()
        self.persist_recognition_history()
        self.ds_status.set(f"人工标注：{folder.name} = {letter}；已追加/更新文本并保存 true_label")

    def undo_last_letter(self):
        if not self.recognition_rows:
            return
        removed = self.recognition_rows.pop()
        self.refresh_recognition_text()
        self.persist_recognition_history()
        self.ds_status.set(f"已移除显示结果 {removed['letter']}；原始轨迹与预测文件保留")

    def clear_recognized_letters(self):
        if not self.recognition_rows:
            return
        if not messagebox.askyesno("清空已识别字母", "清空显示与本地识别历史？原始字母图片和人工标签不会删除。"):
            return
        self.recognition_rows.clear()
        self.refresh_recognition_text()
        self.persist_recognition_history()
        self.ds_status.set("已清空累计字母文本；原始数据保留")

    def clear(self):
        """Clear the canvas and unfinished character, not already saved files."""
        if self.engine and self.engine.alive():
            self.engine.commands.put(("clear",None))
        self.trajectory.clear()
        self.reset_letter()
        self.draw()
        self.status.set("画布和当前未归档字母已清空；磁盘文件不受影响")

    def save(self):
        if not self.trajectory.rows:
            messagebox.showinfo("无轨迹","尚无有效预测轨迹")
            return
        snapshot = [dict(row) for row in self.trajectory.rows]
        def work():
            try:
                path = export_numbered_csv(DATA_DIR,"trajectory",snapshot)
                self.load_events.put(("saved",str(path)))
            except Exception as exc:
                self.load_events.put(("error",f"轨迹 CSV 保存失败：{exc}"))
        threading.Thread(target=work,daemon=False).start()

    def handle_frame(self,row):
        self.raw_last_row = dict(row)
        pred = finite_prediction(row)
        if pred is not None:
            self.raw_history.append(pred)
        if self.display_mode.get() == "原始数据模式":
            self.update_raw_detail()
        for ch in range(9):
            average = row.get(f"s{ch+1}_avg", "")
            raw = row.get(f"s{ch+1}_raw", "")
            self.values[ch].set(f"原始 {raw}\n平均 {float(average):.1f}"
                                if average != "" else f"原始 {raw}\n平均 填充中")
        try:
            settings = self.read_settings()
        except ValueError as exc:
            self.status.set("参数错误："+str(exc))
            return
        strength = extract_strength(row,self.predictor)
        now = time.monotonic()
        accepted,events = self.pen.update(row,strength,settings["depth_min_mm"],
                                          settings["on_strength"],
                                          settings["off_strength"],now)
        if "start" in events:
            self.start_stroke()
        for accepted_row in accepted:
            if self.active_stroke is None:
                self.start_stroke()
            accepted_row["stroke_id"] = self.stroke_number
            accepted_row["character_index"] = self.current_char_id
            accepted_row["signal_strength"] = strength if strength is not None else ""
            accepted_row["segment_id"] = f"{self.serial_session}:pen:{self.current_char_id}:{self.stroke_number}"
            self.active_stroke.append(accepted_row)
            self.trajectory.add(accepted_row)
            self.coords.set(f"X {float(accepted_row['pred_x_mm']):.2f}  "
                            f"Y {float(accepted_row['pred_y_mm']):.2f}  "
                            f"depth {float(accepted_row['pred_depth_mm']):.2f} mm")
        if "end" in events:
            self.finish_stroke()
        if not accepted:
            self.coords.set("当前无有效坐标 / "+self.pen.state)
        self.status.set(f"上游 {row.get('contact_state','?')} · 前端 {self.pen.state} · "
                        f"强度 {strength:.2f}" if strength is not None else
                        f"上游 {row.get('contact_state','?')} · 前端 {self.pen.state} · 等待平均窗口")
        self.update_pen_label()
        self.last_frame_time = now

    def update_pen_label(self):
        self.pen_text.set(f"PEN {self.pen.state} · 当前字母第 {self.current_char_id} 个 · "
                          f"已开始 {len(self.char_strokes)} 笔")

    def tick(self):
        while True:
            try:
                kind,value = self.load_events.get_nowait()
            except queue.Empty:
                break
            if kind == "ok":
                self.predictor = value
                self.status.set("模型已加载；未连接")
            elif kind == "saved":
                self.status.set("轨迹 CSV 已保存："+value)
            elif kind == "char_saved":
                self.saving_character_folders.discard(value)
                self.last_saved = value
                self.status.set("字母预览及独立笔画已保存："+value)
                if self.recognition_busy and self.recognition_target == value:
                    self.start_deepseek_request(Path(value))
            elif kind == "char_save_error":
                folder = value["folder"]
                self.saving_character_folders.discard(folder)
                self.status.set("字母保存失败："+value["error"])
                if self.recognition_busy and self.recognition_target == folder:
                    self.finish_recognition_error("字母保存失败："+value["error"])
            elif kind == "recognition_ok":
                self.handle_recognition_success(value)
            elif kind == "recognition_error":
                self.finish_recognition_error(value)
            else:
                self.status.set("错误："+str(value))

        changed = False
        if self.engine:
            for _ in range(300):
                try:
                    kind,value = self.engine.ui.get_nowait()
                except queue.Empty:
                    break
                if kind == "frame":
                    self.handle_frame(value)
                    changed = True
                elif kind == "clear":
                    self.trajectory.clear()
                    self.reset_letter()
                    changed = True
                elif kind == "record":
                    self.record_text.set("停止记录" if value else "开始记录")
                    self.active_run_id = str(value or "")
                    self.status.set("记录："+str(value or "已停止"))
                elif kind == "closed":
                    self.raw_last_row = None
                    self.update_raw_detail()
                    if self.pen.force_end():
                        self.finish_stroke()
                    self.connect_button.configure(text="连接")
                    self.record_text.set("开始记录")
                    self.coords.set("X —   Y —   depth —")
                    self.status.set("连接结束："+str(value))
                    self.last_pen_up = time.monotonic() if self.char_strokes else None
                    self.update_pen_label()
                elif kind == "status":
                    if self.pen.force_end():
                        self.finish_stroke()
                    self.status.set("上游数据异常："+str(value))
                else:
                    self.status.set("数据异常："+str(value))
            fps = self.engine.fps()
            n = int(self.window.get())
            delay = (n-1)/2/fps*1000 if fps else 0
            self.metrics.set(f"接收 {self.engine.frame_count} 帧 | {fps:.1f} FPS | "
                             f"平均群延迟约 {delay:.0f} ms\n"
                             f"实时数据目录：{self.active_run_id or '未记录'}\n"
                             f"最近字母：{self.last_saved or '尚无'}")

        now = time.monotonic()
        if self.pen.time_check(now):
            self.finish_stroke()
            self.update_pen_label()
            changed = True
        if self.char_strokes and self.active_stroke is None and self.pen.state in ("UP", "LOCKED") and self.last_pen_up is not None:
            try:
                idle_seconds = self.read_settings()["idle_seconds"]
            except ValueError:
                idle_seconds = None
            if idle_seconds is not None and now-self.last_pen_up >= idle_seconds:
                self.end_character(automatic=True)
                changed = True

        if changed:
            self.draw()
        self.tick_id = self.root.after(50,self.tick)

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        width,height = canvas.winfo_width(),canvas.winfo_height()
        if width < 100 or height < 100:
            return
        for value in (-9.6,-4.8,0,4.8,9.6):
            x,y,_ = screen(value,value,width,height)
            canvas.create_line(x,35,x,height-35,fill="#dddddd")
            canvas.create_line(35,y,width-35,y,fill="#dddddd")
            canvas.create_text(x,height-18,text=f"{value:g}")
            canvas.create_text(20,y,text=f"{value:g}")
        x0,y0,_ = screen(-9.6,9.6,width,height)
        x1,y1,_ = screen(9.6,-9.6,width,height)
        canvas.create_rectangle(x0,y0,x1,y1,dash=(4,3),outline="gray",fill="")
        canvas.create_text(width-35,height-18,text="X mm")
        canvas.create_text(35,15,text="Y mm")

        if self.display_mode.get() == "原始数据模式":
            self.draw_raw_data(width,height)
            return

        try:
            diameter = self.read_settings()["diameter_mm"]
        except ValueError:
            diameter = 0.8
        palette = ["#126aaf","#e76b32","#2c996b","#8a55ad"]
        groups = self.trajectory.segments()
        by_segment = {}
        if self.optimized_display.get():
            for item in self.trajectory.rows:
                by_segment.setdefault(item["segment_id"], []).append(item)
        # Render only the newest points, but never discard any exported data.
        total = 0
        for stroke_number,(segment,points) in enumerate(reversed(groups)):
            if total > 5000:
                break
            color = palette[(len(groups)-1-stroke_number) % len(palette)]
            if self.optimized_display.get():
                # Stored rows are already grouped by one frontend stroke.
                points = optimize_stroke(by_segment.get(segment, []))
            else:
                points = [(float(x),float(y)) for x,y in points]
            points = points[-min(5000-total, len(points)):]
            for x,y in points:
                px,py,scale = screen(x,y,width,height)
                radius = max(3,diameter*scale/2)
                canvas.create_oval(px-radius,py-radius,px+radius,py+radius,
                                   fill=color,outline="")
            total += len(points)
        # No unconditional red circle on the last prediction: it caused the
        # former apparent 'center dot' to be highlighted after release.

    def close(self):
        if self.engine and self.engine.alive():
            self.engine.disconnect()
            self.root.after(100,self.close)
            return
        if self.char_strokes:
            self.end_character()
        self.root.after_cancel(self.tick_id)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
