
"""저장한 39개 표본에서 recall_v2 결과를 CPU로 다시 계산한다."""

import json
from pathlib import Path

from score_video_annotations import digest, load, score


REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "docs/results/recall-v2"
COMMON_SCORES = (0.15, 0.20, 0.25)


def main():
    locked = load(DATA / "locked-protocol.json")
    suite = load(DATA / "suite.json")
    truth_file = DATA / "ground-truth.json"
    if digest(DATA / "suite.json") != locked["suite_sha256"]:
        raise ValueError("영상 명세의 SHA-256이 평가 기록과 다릅니다.")
    if digest(truth_file) != locked["ground_truth_sha256"]:
        raise ValueError("정답의 SHA-256이 평가 기록과 다릅니다.")

    gt = load(truth_file)
    saved = load(DATA / "sample-predictions.json")
    images_by_video = {
        video["id"]: [image for image in gt["images"] if image["video_id"] == video["id"]]
        for video in suite["videos"]
    }
    if saved["minimum_score"] > min(*COMMON_SCORES, *locked["thresholds"].values()):
        raise ValueError("저장한 예측의 최소 점수보다 낮은 채점 점수가 있습니다.")

    report = {}
    for model, threshold in locked["thresholds"].items():
        by_video = saved["models"][model]
        per_video = {}
        pooled_predictions = []
        for video_id, images in images_by_video.items():
            image_ids = {image["id"] for image in images}
            subset = {"images": images}
            for key in ("annotations", "exclusions"):
                subset[key] = [row for row in gt[key] if row["image_id"] in image_ids]
            predictions = by_video[video_id]
            if any(pred["image_id"] not in image_ids for pred in predictions):
                raise ValueError(f"{video_id}의 예측과 주석에 서로 다른 표본이 있습니다.")
            pooled_predictions.extend(predictions)
            per_video[video_id] = {
                str(iou): score(subset, predictions, threshold, iou) for iou in (0.30, 0.50)
            }

        report[model] = {
            "fixed_threshold": threshold,
            "pooled": {
                str(iou): score(gt, pooled_predictions, threshold, iou) for iou in (0.30, 0.50)
            },
            "per_video": per_video,
            "common_thresholds_iou_030": {
                f"{point:.2f}": score(gt, pooled_predictions, point, 0.30) for point in COMMON_SCORES
            },
        }
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
