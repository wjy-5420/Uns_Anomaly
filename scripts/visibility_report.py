"""Publish reports without promoting incomplete geometry or labels to success."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from statistics import median

import numpy as np

from scripts.realiad_visibility_audit import SIZE, draw_grid, write_csv


def write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text())


def run(output, viewpoint):
    source = read(output / "dataset_audit.json")
    roi = read(output / "visibility_roi_manifest.json")
    templates = read(output / "template_manifest.json")
    labels = read(output / "dataset_label_validation.json")
    geometry = read(viewpoint / "manifest.json")
    pair = read(output / "canonical_surface_review" / "pair-transfer-manifest.json")
    shutil.copyfile(viewpoint / "geometry_metrics.csv", output / "geometry_metrics.csv")
    distributions = {}
    with (output / "category_view_distribution.csv").open() as stream:
        for row in csv.DictReader(stream):
            pattern = row["pattern"]
            key = row["category"]
            counter = distributions.setdefault(key, Counter())
            counter[pattern.count("1"), "?" in pattern] += int(row["cases"])
    with (output / "product_capture_patterns.csv").open() as stream:
        patterns = {row["capture_id"]: row["annotation_pattern"] for row in csv.DictReader(stream)}
    audits, spatial = [], {}
    groups, unknown_reasons = {}, Counter()
    with (output / "product_view_manifest.csv").open() as stream:
        for row in csv.DictReader(stream):
            capture = row["capture_id"]
            allowed = row["calibration_allowed"] == "True"
            groups[capture] = groups.get(capture, True) and allowed
            if row["annotation_status"] not in ("NG_ANNOTATED", "OK_VERIFIED"):
                unknown_reasons[row["reason"]] += 1
            if row["annotation_status"] == "NG_ANNOTATED":
                audits.append(int(row["mask_pixels"]))
                pattern = patterns[capture]
                observed = pattern.count("1")
                status = "incomplete_lower_bound" if "?" in pattern else "complete"
                key = status, observed, row["category"], row["defect_type"]
                data = spatial.setdefault(key, {})
                view_key = (row["view_id"], "center")
                panel = data.setdefault(view_key, np.zeros((SIZE, SIZE), np.float32))
                x = int(float(row["center_x"]) * SIZE / int(row["width"]))
                y = int(float(row["center_y"]) * SIZE / int(row["height"]))
                panel[y, x] += 1
    for (status, observed, category, code), panels in spatial.items():
        folder = output / "defect_location_heatmaps" / "center_by_annotation_count" / status / str(observed) / category
        folder.mkdir(parents=True, exist_ok=True)
        draw_grid(panels, folder / f"{code}.png", kinds=("center",))
        np.savez_compressed(folder / f"{code}.npz", **{key[0]: panel for key, panel in panels.items()})
    write_csv(output / "complete_view_patterns.csv", [
        {"pattern": key, "cases": value} for key, value in source["exact_ng_patterns"].items()])
    dev_patterns = Counter(pattern for capture, pattern in patterns.items()
                           if groups[capture] and "/NG/" in capture)
    write_csv(output / "development_only_view_patterns.csv", [
        {"pattern": pattern, "cases": count, "complete": "?" not in pattern}
        for pattern, count in sorted(dev_patterns.items())], ("pattern", "cases", "complete"))
    write_csv(output / "annotation_unknown_summary.csv", [
        {"reason": reason, "views": count} for reason, count in sorted(unknown_reasons.items())])
    exact = sum(source["exact_ng_patterns"].values())
    incomplete = sum(source["partial_patterns"].values())
    lines = [
        "# Real-IAD 시점별 불량 관측 분포", "",
        f"현재 미러 JPG **{source['files']['.jpg']:,}장**, PNG **{source['files']['.png']:,}장**을 확인했다.",
        f"팀 manifest {source['manifest_rows']:,}행 중 현재 미러에 없는 JPG는 {source['manifest_absent_images']:,}장이다.",
        f"연결 PNG {source['matched_png_paths']:,}장, 연결되지 않은 PNG {source['orphan_png_paths']:,}장이다.",
        f"촬영 세트 OK {source['capture_groups'].get('OK',0):,}, NG {source['capture_groups'].get('NG',0):,}다.",
        "촬영 그룹 키는 품목·정규화 serial·OK/NG·해결된 불량 코드·timestamp다.",
        "제품 수준 중복 방지에는 보수적인 품목·serial ID를 사용한다.",
        f"확정 NG 패턴 {exact:,}세트와 미확인 포함 패턴 {incomplete:,}세트를 분리했다.",
        f"양성 마스크 면적 중앙값 {median(audits):,.0f}px, 다계조 양성 마스크 {source['nonbinary_positive_masks']:,}장.",
        "팀 데이터 계약과 동일한 grayscale > 0을 사용하고 ≥128의 픽셀 수도 별도 기록했다.",
        "마스크가 없거나 비면 NG 제품의 해당 시점은 미확인이다. 여러 양성 시점은 동일 물리 결함을 입증하지 않는다.",
        "중심 히트맵을 확정 관측 수와 미확인 포함 최소 양성 관측 수별로 분리했다.",
        "지표는 원본 raster를 기준으로 한다. 검증된 실제 NG의 instance Product ROI가 없어 제품 경계 거리와 정렬 후 ROI 열지도는 미측정이다.",
        f"팀 개발 분할은 Windows notebook 기반이고 공식 Real-IAD 분할은 미확인이다. 품목·serial의 교차 분할 {source['conservative_serial_split_conflicts']:,}개는 개발 집계에서 제외했다.",
        "팀 분할의 train에 해당하는 집계를 별도 표시했다. 이 작업에서 생성 정책을 학습하거나 평가 데이터로 조정하지 않았다.",
        "", "[원본·라벨 감사](dataset_audit.json) · [품목별 패턴](category_view_distribution.csv) · [결함별 패턴](defect_type_view_distribution.csv) · [동시 관측](view_cooccurrence.csv)",
        "", "| 품목 | 표시 1뷰 | 표시 2뷰 | 표시 3뷰 | 표시 4뷰 | 표시 5뷰 | 미확인 포함 전체 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item, row in sorted(distributions.items()):
        n = [row[i, False] + row[i, True] for i in range(1, 6)]
        unknown = sum(count for (_, flag), count in row.items() if flag)
        lines.append(f"| {item} | " + " | ".join(f"{x:,}" for x in [*n, unknown]) + " |")
    write(output / "REAL_IAD_VIEW_DISTRIBUTION_REPORT.md", lines)
    roi_rows = [r for r in roi["rows"] if r["partially_resolved_shared_support_px"]]
    write(output / "VISIBILITY_ROI_REPORT.md", [
        "# 가시성 ROI 검증", "",
        "eraser·mint·end_cap의 실제 정상 C1–C5 입력을 사용했다. 원본 해상도 Product ROI 및 5개 상태 벡터를 저장했다.",
        "정렬 또는 물리 가시성이 부족한 픽셀은 Unknown이다. 보조 confidence 맵은 증거 존재 여부(0/1)를 뜻한다.",
        f"30개 클래스의 정합·가시성 검사에서 전체 조건을 승인한 개체는 {geometry['classes_requiring_physical_review']}개다.",
        f"end_cap C2–C4의 3D 대응에서 부분 공유 근거는 {[(r['view'], r['partially_resolved_shared_support_px']) for r in roi_rows]}이다.",
        "해당 부분 공유 픽셀은 나머지 3뷰가 미확인이라 전 시점 패턴 승인을 받지 않았다.",
        "검증된 Exclusive ROI, 완전한 Shared 패턴, Global Shared ROI는 0개다.",
        "", "[시점별 ROI 수치](visibility_roi_metrics.csv) · [기하 수치](geometry_metrics.csv) · [5시점 비교](five_view_comparisons/)",
    ])
    write(output / "ROI_TEMPLATE_VALIDATION_REPORT.md", [
        "# 가시성 ROI 템플릿 일반화", "",
        f"대표 {len(templates)}품목 모두 완전한 물리 가시성 근거가 부족했다. 승인 템플릿과 독립 개체 합격은 각각 0개다.",
        "일치 투영 패턴을 보수적으로 교집합으로 유지하는 consensus를 단위 테스트했다.",
        "실제 템플릿이 실패하거나 미확인이면 개체별 기하를 다시 확인하며 근거가 부족하면 생성을 차단한다.",
        "", "[템플릿 상태](template_manifest.json) · [일반화 수치](template_generalization_metrics.csv)",
    ])
    write(output / "VISIBILITY_AWARE_GENERATION_REPORT.md", [
        "# 가시성 기반 결함 생성 검증", "",
        "기준 1회 생성과 3D 표면 잔차 전달 경로를 연결했다. eraser HS가 승인되면 E13 guide와 calibration 해시를 확인하도록 구성했다.",
        "가시성이 검증된 모든 대상 뷰를 포함하고, 확인된 비가시 뷰는 원본을 유지한다.",
        "실제 승인된 단일·부분·전체 시점 패키지는 각각 0개, 신규 AnomalyAny 호출 0회, 신규 실제 추론 이미지 0장이다.",
        f"end_cap 회귀에 저장된 C2 실제 잔차를 C4에 직접 전달했다. 독립 기준점 오차 {pair['independent_landmark_error_px']:.3f}px, "
        f"변경 {pair['direct_depth_transfer']['changed_pixels']}px, 마스크·ROI 밖 0px이다.",
        "과거 별도 C4 refinement와 현재 직접 3D 합성을 구분한다. 다른 세 시점은 미확인이다.",
        "독립 프리뷰와 물리 경로의 실제 분포 비교는 승인된 물리 생성 제품이 없어 산출하지 않았다.",
        "", "[C2→C4 직접 전달](canonical_surface_review/defect_transfer_comparison.jpg)",
    ])
    write(output / "DATASET_LABEL_VALIDATION_REPORT.md", [
        "# 데이터셋 라벨 검증", "",
        "한 뷰라도 NG면 제품 NG다. 다섯 뷰가 검증된 OK일 때 제품 OK다.",
        "NG와 UNKNOWN이 함께 있는 제품도 OR 판정은 NG이며 학습 데이터 삽입은 차단한다.",
        "비가시 OK는 빈 마스크와 원본 RGB 픽셀 일치가 필요하다. 검증한 다섯 뷰와 physical product split을 요구한다.",
        f"실제 생성 제출 {labels['real_packages_submitted']}개, 실제 패키지 통과 {labels['real_packages_verified']}개다.",
        "정상 및 1~5 NG의 OR 정책, 미확인 제외와 제품간 분할 누출 차단을 합성 시험에서 확인했다.",
        "", "[라벨 검증 결과](dataset_label_validation.json)",
    ])
    records = [
        {"case": item, "status": "BLOCKED", "anomalyany_calls": 0, "generated_views": 0,
         "reason": "physical_visibility_not_established"} for item in roi["items"]]
    records.append({"case": "end_cap C2 to C4", "status": "HISTORICAL_PAIR_TRANSFER_ONLY",
                    "anomalyany_calls": 0, "generated_views": 0, "direct_composites": 1,
                    "reason": "remaining_three_views_unknown"})
    with (output / "generation_manifest.jsonl").open("w") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
    with (output / "generation_metrics.csv").open("w", newline="") as stream:
        keys = list(dict.fromkeys(k for row in records for k in row))
        csv_writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        csv_writer.writeheader()
        csv_writer.writerows(records)
    timing = output / "dataset-audit.time"
    metrics = []
    if timing.is_file():
        metrics = [f"- {line.strip()}" for line in timing.read_text().splitlines()
                   if any(key in line for key in ("Elapsed", "Maximum resident", "Swaps", "Exit status"))]
    write(output / "EXECUTION_RESOURCE_REPORT.md", [
        "# 실행 자원", "",
        "WSL CPU에서 이미지는 헤더 단위로 읽고 PNG는 한 번에 한 장만 분석했다.",
        "제품별 VGGT·MASt3R 아티팩트, 모델·입력 해시를 저장하고 모델을 순차 로드했다.",
        "대표 ROI 검증에서는 저장된 기하와 기준 추론을 재사용했다. 새 AnomalyAny 호출은 0회다.",
        "", *metrics,
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--viewpoint", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.viewpoint)
