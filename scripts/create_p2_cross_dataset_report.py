"""Create a DSC/mIoU ablation report for matched ISIC18 and ISIC17 runs."""

from __future__ import annotations

import copy
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image
from scipy import stats
from openpyxl.worksheet.pagebreak import Break


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "reports" / "report_gwsa_ablations.xlsx"
OUTPUT = ROOT / "reports" / "report_p2_all_models_isic18_isic17.xlsx"
METRICS = ("dice", "iou")


@dataclass(frozen=True)
class Model:
    label: str
    run_isic18: str
    run_isic17: str
    params: int


MODELS = (
    Model("EGE-UNet gốc (paper baseline)", "baseline", "baseline", 53374),
    Model("EGA v3", "ega_v4", "ega_v4", 54118),
    Model("GWSA feature-only", "gsab_feature_only", "gsab-feature-only", 51096),
    Model("GWSA feature only + cross share", "isic18_gsab_cross_feature_gate_shared", "gsab-cross-share", 51866),
    Model("GWSA feature only + cross share + postmix", "gsab-cross-share-postmix", "gsab-cross-share-postmix", 54176),
    Model("GWSA feature only + cross share + spatial postmix", "gsab-cross-share-local-postmix", "gsab-cross-share-local-postmix", 56036),
)


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_id", *METRICS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        values = {}
        for row in reader:
            image_id = row["image_id"]
            if image_id in values:
                raise ValueError(f"Duplicate image_id {image_id!r} in {path}")
            values[image_id] = {metric: float(row[metric]) for metric in METRICS}
    if not values:
        raise ValueError(f"No rows in {path}")
    return values


def read_pooled_metrics(log_path: Path) -> dict[str, float]:
    """Read pixel-pooled mIoU and DSC emitted by the test loop."""
    lines = log_path.read_text(encoding="utf-8").splitlines()
    line = next((line for line in reversed(lines) if "test of best model" in line), None)
    if line is None:
        raise ValueError(f"Could not find final test metrics in {log_path}")
    miou = re.search(r"miou:\s*([0-9.eE+-]+)", line)
    dice = re.search(r"f1_or_dsc:\s*([0-9.eE+-]+)", line)
    if not miou or not dice:
        raise ValueError(f"Could not parse pooled metrics in {log_path}")
    return {"iou": float(miou.group(1)), "dice": float(dice.group(1))}


def mask_areas(mask_dir: Path, image_ids: set[str]) -> dict[str, float]:
    """Read foreground fraction from the saved 256×256 ground-truth masks."""
    masks = {}
    for path in mask_dir.iterdir():
        if path.is_file():
            masks[path.stem.removesuffix("_segmentation")] = path
    missing = sorted(image_ids.difference(masks))
    if missing:
        raise ValueError(f"Masks missing for test IDs: {missing[:3]}")
    areas = {}
    for image_id in image_ids:
        values = np.asarray(Image.open(masks[image_id]))
        foreground = np.any(values != 0, axis=-1) if values.ndim == 3 else values != 0
        areas[image_id] = float(foreground.mean())
    return areas


def split_small_large(areas: dict[str, float]) -> tuple[list[str], list[str], float, float]:
    """Median split: lower half is small, upper half is large."""
    ordered = sorted(areas, key=lambda image_id: (areas[image_id], image_id))
    cut = len(ordered) // 2
    small, large = ordered[:cut], ordered[cut:]
    return small, large, areas[small[-1]], areas[large[0]]


def mean_sd(values: dict[str, dict[str, float]], ids: list[str], metric: str) -> tuple[float, float]:
    scores = np.asarray([values[image_id][metric] for image_id in ids], dtype=np.float64)
    return float(scores.mean()), float(scores.std(ddof=1))


def paired_stats(baseline, candidate, ids: list[str], metric: str) -> tuple[float, float, float]:
    reference = np.asarray([baseline[image_id][metric] for image_id in ids], dtype=np.float64)
    test = np.asarray([candidate[image_id][metric] for image_id in ids], dtype=np.float64)
    result = stats.ttest_rel(test, reference, alternative="two-sided")
    return float((test - reference).mean() * 100), float(result.statistic), float(result.pvalue)


def copy_style(source, destination) -> None:
    destination._style = copy.copy(source._style)
    destination.font = copy.copy(source.font)
    destination.fill = copy.copy(source.fill)
    destination.border = copy.copy(source.border)
    destination.alignment = copy.copy(source.alignment)
    destination.protection = copy.copy(source.protection)
    destination.number_format = source.number_format


def bold(cell) -> None:
    font = copy.copy(cell.font)
    font.bold = True
    cell.font = font


def style_row(ws, template_ws, row: int, template_row: int, columns: int = 8) -> None:
    for column in range(1, columns + 1):
        copy_style(template_ws.cell(template_row, column), ws.cell(row, column))


def merged_bar(ws, template_ws, row: int, text: str, template_row: int, end_column: int = 8) -> None:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=end_column)
    style_row(ws, template_ws, row, template_row, columns=end_column)
    ws.cell(row, 1).value = text


def add_summary(ws, template_ws, start_row: int, title: str, rows, ids: list[str], show_pooled: bool) -> int:
    merged_bar(
        ws,
        template_ws,
        start_row,
        title,
        11 if show_pooled else 29,
        # The overall summary ends at column G (DSC pooled); subgroup
        # summaries end at E (mIoU).  Column H belongs only to t-test tables.
        end_column=7 if show_pooled else 5,
    )
    header_row = start_row + 1
    style_row(ws, template_ws, header_row, 12 if show_pooled else 30)
    headers = ["Model", "Loss", "Params", "DSC (%)", "mIoU (%)"]
    if show_pooled:
        headers += ["mIoU pooled (%)", "DSC pooled (%)"]
    for column, value in enumerate(headers, start=1):
        ws.cell(header_row, column).value = value
    current = header_row + 1
    for model, values, pooled in rows:
        style_row(ws, template_ws, current, 13 if show_pooled else 31)
        ws.cell(current, 1).value = model.label
        ws.cell(current, 2).value = "BCE + Dice"
        ws.cell(current, 3).value = model.params
        ws.cell(current, 3).number_format = "#,##0"
        for column, metric in ((4, "dice"), (5, "iou")):
            mean, sd = mean_sd(values, ids, metric)
            ws.cell(current, column).value = f"{mean * 100:.2f} ± {sd * 100:.2f}"
        if show_pooled:
            ws.cell(current, 6).value = pooled["iou"] * 100
            ws.cell(current, 7).value = pooled["dice"] * 100
            ws.cell(current, 6).number_format = "0.00"
            ws.cell(current, 7).number_format = "0.00"
        current += 1
    # Emphasize the best metric values in each test subset.  Ties are retained.
    for column, metric in ((4, "dice"), (5, "iou")):
        best = max(mean_sd(values, ids, metric)[0] for _, values, _ in rows)
        for row, (_, values, _) in enumerate(rows, start=header_row + 1):
            if np.isclose(mean_sd(values, ids, metric)[0], best):
                bold(ws.cell(row, column))
    if show_pooled:
        for column, metric in ((6, "iou"), (7, "dice")):
            best = max(pooled[metric] for _, _, pooled in rows)
            for row, (_, _, pooled) in enumerate(rows, start=header_row + 1):
                if np.isclose(pooled[metric], best):
                    bold(ws.cell(row, column))
    return current


def add_paired_table(ws, template_ws, start_row: int, title: str, rows, ids: list[str]) -> int:
    merged_bar(ws, template_ws, start_row, title, 19)
    style_row(ws, template_ws, start_row + 1, 20)
    style_row(ws, template_ws, start_row + 2, 21)
    ws.merge_cells(start_row=start_row + 1, start_column=1, end_row=start_row + 2, end_column=1)
    ws.merge_cells(start_row=start_row + 1, start_column=2, end_row=start_row + 2, end_column=2)
    ws.merge_cells(start_row=start_row + 1, start_column=3, end_row=start_row + 1, end_column=5)
    ws.merge_cells(start_row=start_row + 1, start_column=6, end_row=start_row + 1, end_column=8)
    ws.cell(start_row + 1, 1).value = "Biến thể"
    ws.cell(start_row + 1, 2).value = "n"
    ws.cell(start_row + 1, 3).value = "DSC"
    ws.cell(start_row + 1, 6).value = "mIoU"
    for first_column in (3, 6):
        for offset, value in enumerate(("Δ (%)", "t", "p hai phía")):
            ws.cell(start_row + 2, first_column + offset).value = value
    baseline = rows[0][1]
    current = start_row + 3
    for model, values, _ in rows[1:]:
        style_row(ws, template_ws, current, 22)
        ws.cell(current, 1).value = model.label
        ws.cell(current, 2).value = len(ids)
        for first_column, metric in ((3, "dice"), (6, "iou")):
            delta, statistic, p_value = paired_stats(baseline, values, ids, metric)
            ws.cell(current, first_column).value = delta
            ws.cell(current, first_column + 1).value = statistic
            ws.cell(current, first_column + 2).value = p_value
            for column in range(first_column, first_column + 3):
                ws.cell(current, column).number_format = "0.0000"
            if p_value < 0.05:
                bold(ws.cell(current, first_column))
                bold(ws.cell(current, first_column + 2))
        current += 1
    return current


def build_sheet(ws, template_ws, dataset_name: str, split_note: str, source_note: str, result_root: Path, mask_dir: Path, run_field: str) -> None:
    rows = []
    for model in MODELS:
        run_root = result_root / getattr(model, run_field)
        rows.append((model, read_metrics(run_root / "test_per_image_metrics.csv"), read_pooled_metrics(run_root / "log/train.info.log")))
    baseline_ids = set(rows[0][1])
    if any(set(values) != baseline_ids for _, values, _ in rows[1:]):
        raise ValueError(f"{dataset_name}: model test IDs do not match")
    all_ids = sorted(baseline_ids)
    small_ids, large_ids, small_limit, large_limit = split_small_large(mask_areas(mask_dir, baseline_ids))

    ws.title = dataset_name
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    for column, width in {"A": 48, "B": 12, "C": 13, "D": 18, "E": 19, "F": 18, "G": 18, "H": 19}.items():
        ws.column_dimensions[column].width = width

    merged_bar(ws, template_ws, 1, f"Báo cáo {dataset_name}", 1)
    merged_bar(ws, template_ws, 2, "So sánh EGE-UNet gốc (paper baseline) và các biến thể EGA/GWSA", 2)
    merged_bar(ws, template_ws, 4, "Ghi chú", 4)
    notes = (
        split_note,
        "Chọn checkpoint theo validation loss thấp nhất; đánh giá cuối cùng trên test riêng.",
        "Loss: BCE + Dice.",
        f"Phân nhóm theo tỷ lệ diện tích mask thật: nhỏ ≤ {small_limit * 100:.2f}% (n = {len(small_ids)}); lớn ≥ {large_limit * 100:.2f}% (n = {len(large_ids)}).",
        "DSC/mIoU = trung bình ± SD theo ảnh; pooled = pixel gộp; paired t-test hai phía, p chưa hiệu chỉnh; mốc so sánh là paper baseline.",
    )
    for row, note in enumerate(notes, start=5):
        merged_bar(ws, template_ws, row, note, 5)
    ws.cell(9, 1).comment = openpyxl.comments.Comment(source_note, "Codex")

    current = add_summary(ws, template_ws, 11, f"Toàn bộ test (n = {len(all_ids)} ảnh)", rows, all_ids, True)
    current += 1
    current = add_paired_table(ws, template_ws, current, "Paired t-test hai phía — toàn bộ test, so với EGE-UNet gốc (Δ = biến thể − baseline)", rows, all_ids)
    current += 1
    ws.row_breaks.append(Break(id=current - 1))
    current = add_summary(ws, template_ws, current, f"Nhỏ (n = {len(small_ids)} ảnh)", rows, small_ids, False)
    current += 1
    current = add_paired_table(ws, template_ws, current, "Paired t-test hai phía — lesion nhỏ, so với EGE-UNet gốc (Δ = biến thể − baseline)", rows, small_ids)
    current += 1
    ws.row_breaks.append(Break(id=current - 1))
    current = add_summary(ws, template_ws, current, f"Lớn (n = {len(large_ids)} ảnh)", rows, large_ids, False)
    current += 1
    current = add_paired_table(ws, template_ws, current, "Paired t-test hai phía — lesion lớn, so với EGE-UNet gốc (Δ = biến thể − baseline)", rows, large_ids)
    current += 1
    merged_bar(ws, template_ws, current, "Ghi chú: paired t-test hai phía theo từng ảnh; p chưa hiệu chỉnh cho multiple comparisons.", 65)
    for row in range(1, current + 1):
        ws.row_dimensions[row].height = 25
        alignment = copy.copy(ws.cell(row, 1).alignment)
        alignment.wrap_text = True
        ws.cell(row, 1).alignment = alignment
    for row in (1, 2, 4):
        ws.row_dimensions[row].height = 21
    ws.row_dimensions[current].height = 30


def main() -> None:
    template = openpyxl.load_workbook(TEMPLATE)
    template_ws = template.active
    workbook = openpyxl.Workbook()
    build_sheet(workbook.active, template_ws, "ISIC2018", "Dữ liệu ISIC2018: giữ nguyên tập train; 808 ảnh validation ban đầu được chia val:test theo seed 42, cho tỷ lệ train:val:test = 70:10:20.", "Nguồn: results_p2/; mask: data/isic2018/test/masks/.", ROOT / "results_p2", ROOT / "data/isic2018/test/masks", "run_isic18")
    build_sheet(workbook.create_sheet(), template_ws, "ISIC2017", "Dữ liệu ISIC2017: đánh giá trên test split gồm 433 ảnh; seed = 42.", "Nguồn: results_p2_17/; mask: data/isic2017/test/masks/.", ROOT / "results_p2_17", ROOT / "data/isic2017/test/masks", "run_isic17")
    workbook.properties.title = "So sánh EGA/GWSA với paper baseline trên ISIC2018 và ISIC2017"
    workbook.properties.creator = "Codex"
    workbook.save(OUTPUT)
    print(f"Created: {OUTPUT}")


if __name__ == "__main__":
    main()
