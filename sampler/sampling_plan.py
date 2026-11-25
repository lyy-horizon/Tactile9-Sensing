"""CSV discrete-point plans. Pure parsing/validation; never opens serial ports."""
import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from sampling_core import Calibration, MAX_DEPTH, MAX_POINTS, LIMIT, finite

CSV_FIELDS = ('dx_mm', 'dy_mm', 'depth_mm', 'settle_s', 'duration_s', 'repeats')
LEGACY_FIELDS = {'point_id', 'dx', 'dy', 'depth', 'X', 'Y', 'Z', 'surface_z'}


@dataclass(frozen=True)
class SampleRow:
    dx: float
    dy: float
    depth: float
    settle_s: float = 1.0
    duration_s: float = 3.0
    repeats: int = 1
    source_line: int = 0


@dataclass(frozen=True)
class DiscretePlan:
    rows: tuple
    calibration: Calibration = Calibration()
    source_name: str = ''
    source_sha256: str = ''
    settle: float = 1.0
    duration: float = 3.0

    def points(self):
        self.calibration.validate()
        if not self.rows or len(self.rows) > MAX_POINTS:
            raise ValueError(f'离散计划需包含 1～{MAX_POINTS} 行')
        points = []
        for i, row in enumerate(self.rows, 1):
            try:
                for value in (row.dx, row.dy, row.depth, row.settle_s, row.duration_s):
                    finite(value)
                if not -LIMIT <= row.dx <= LIMIT or not -LIMIT <= row.dy <= LIMIT:
                    raise ValueError('X/Y 偏移必须在 -18～18 mm 内')
                if not 0 <= row.depth <= MAX_DEPTH:
                    raise ValueError('下压深度必须在 0～10 mm 内')
                if not .5 <= row.settle_s <= 30 or not 1 <= row.duration_s <= 30:
                    raise ValueError('停稳时间 0.5～30 秒；采集时间 1～30 秒')
                if type(row.repeats) is not int or not 1 <= row.repeats <= 1000:
                    raise ValueError('repeats 必须为 1～1000 的整数')
                if len(points) + row.repeats > MAX_POINTS:
                    raise ValueError(f'重复展开后超过 {MAX_POINTS} 点，请分批导入')
                x = round(self.calibration.cx + row.dx, 5)
                y = round(self.calibration.cy + row.dy, 5)
                surface = self.calibration.height(x, y)
                pos = {'X': x, 'Y': y, 'Z': round(surface-row.depth, 5)}
                self.calibration.check_position(pos, 1e-6)
                for repeat in range(1, row.repeats+1):
                    points.append({'point_id': len(points)+1, 'dx': row.dx, 'dy': row.dy,
                                   'depth': row.depth, **pos, 'surface_z': round(surface, 5),
                                   'settle_s': row.settle_s, 'duration_s': row.duration_s,
                                   'source_line': row.source_line or i+1, 'repeat_index': repeat})
            except (ValueError, TypeError) as exc:
                raise ValueError(f'CSV 第 {row.source_line or i+1} 行：{exc}') from exc
        return points


def read_csv_plan(path, calibration, default_settle=1.0, default_duration=3.0):
    """Read one immutable snapshot; row order and duplicate rows are preserved."""
    with Path(path).open('rb') as f:
        raw = f.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError('CSV 超过 2 MB，请拆分计划')
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('请保存为 CSV UTF-8（逗号分隔），不支持 XLSX/GBK') from exc
    try:
        reader = csv.DictReader(io.StringIO(text, newline=''), strict=True)
        headers = reader.fieldnames
        if not headers or len(headers) != len(set(headers)):
            raise ValueError('CSV 表头为空或有重复列')
        keys = set(headers)
        legacy = keys == LEGACY_FIELDS
        if not legacy and (not set(CSV_FIELDS[:3]) <= keys or keys-set(CSV_FIELDS)):
            raise ValueError('表头须包含 dx_mm,dy_mm,depth_mm；可选 settle_s,duration_s,repeats。也支持旧版完整计划导出表头。')
        rows = []
        old_positions = []
        for record in reader:
            line = reader.line_num
            if len(rows) >= MAX_POINTS:
                raise ValueError(f'CSV 超过 {MAX_POINTS} 行，请分批')
            if None in record or any(v is None for v in record.values()):
                raise ValueError(f'CSV 第 {line} 行：列数与表头不一致')
            try:
                dx, dy, depth = (finite(record[k]) for k in (('dx','dy','depth') if legacy else CSV_FIELDS[:3]))
                settle = finite(record.get('settle_s','').strip() or default_settle)
                duration = finite(record.get('duration_s','').strip() or default_duration)
                repeat_text = record.get('repeats','').strip() or '1'
                if not repeat_text.isascii() or not repeat_text.isdigit():
                    raise ValueError('repeats 必须填写整数，例如 3')
                row = SampleRow(dx, dy, depth, settle, duration, int(repeat_text), line)
                if legacy:
                    if not record['point_id'].isdigit() or int(record['point_id']) < 1:
                        raise ValueError('旧计划 point_id 必须为正整数')
                    old_positions.append((line, {k:finite(record[k]) for k in ('X','Y','Z','surface_z')}))
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'CSV 第 {line} 行：{exc}') from exc
    except csv.Error as exc:
        raise ValueError(f'CSV 语法错误：{exc}') from exc
    plan = DiscretePlan(tuple(rows), calibration, Path(path).name, hashlib.sha256(raw).hexdigest())
    points = plan.points()
    for (line, old), point in zip(old_positions, points):
        if any(abs(old[k]-point[k]) > .001 for k in old):
            raise ValueError(f'CSV 第 {line} 行：旧计划绝对坐标与当前校准不一致；请核对中心，或仅按新模板填写相对偏移后重新预览')
    return plan


def write_csv_plan(path, plan):
    """Export re-importable rows, including explicit acquisition times."""
    points = plan.points()
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        if isinstance(plan, DiscretePlan):
            for row in plan.rows:
                writer.writerow((row.dx, row.dy, row.depth, row.settle_s, row.duration_s, row.repeats))
        else:
            for point in points:
                writer.writerow((point['dx'], point['dy'], point['depth'], plan.settle, plan.duration, 1))
