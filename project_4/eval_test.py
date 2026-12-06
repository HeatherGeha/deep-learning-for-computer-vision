import argparse
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.ops import nms, roi_align

from datasets import PotholesDataset
from proposals import LoadProposals
import cnn
import resnet

MODEL_BUILDERS = {
    "cnn": cnn,
    "resnet18": resnet,
}

DEFAULT_NMS_SWEEP = [0.05, 0.10, 0.15, 0.20]
DEFAULT_SCORE_SWEEP = [0.30, 0.50, 0.70, 0.75, 0.80, 0.85, 0.90]
VIS_SCORE_THRESHOLDS = [0.30, 0.70, 0.75, 0.80, 0.85, 0.90]


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU between boxes_a (N, 4) and boxes_b (M, 4) in [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-8), 0.0)


def compute_metrics_from_records(records: list[dict], iou_thresh: float = 0.5) -> dict:
    """Computes TP, FP, FN, precision, recall, and AP across all test images."""
    total_gt = sum(len(r["gt_boxes"]) for r in records)
    if total_gt == 0:
        return {
            "ap": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "max_recall": 0.0,
            "num_detections": 0,
        }

    matched_gt = {img_idx: np.zeros(len(r["gt_boxes"]), dtype=bool) for img_idx, r in enumerate(records)}
    all_preds = []

    for img_idx, r in enumerate(records):
        boxes = r["boxes"]
        scores = r["scores"]
        gt_boxes = r["gt_boxes"]
        ious = compute_iou_matrix(boxes, gt_boxes)

        for det_idx in range(len(boxes)):
            score = float(scores[det_idx])
            best_gt = int(np.argmax(ious[det_idx])) if len(gt_boxes) > 0 else -1
            best_iou = float(ious[det_idx, best_gt]) if best_gt >= 0 else 0.0
            all_preds.append((score, img_idx, best_gt, best_iou))

    all_preds.sort(key=lambda item: item[0], reverse=True)

    tp_flags = np.zeros(len(all_preds), dtype=np.float64)
    fp_flags = np.zeros(len(all_preds), dtype=np.float64)

    for i, (_, img_idx, best_gt, best_iou) in enumerate(all_preds):
        if best_gt >= 0 and best_iou >= iou_thresh and not matched_gt[img_idx][best_gt]:
            matched_gt[img_idx][best_gt] = True
            tp_flags[i] = 1.0
        else:
            fp_flags[i] = 1.0

    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    tp_total = int(np.sum(tp_flags))
    fp_total = int(np.sum(fp_flags))
    fn_total = int(total_gt - tp_total)

    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / total_gt
    max_recall = float(recalls[-1]) if len(recalls) > 0 else 0.0

    return {
        "ap": ap,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": float(precision),
        "recall": float(recall),
        "max_recall": max_recall,
        "num_detections": len(all_preds),
    }


def apply_nms_and_score_filter(
    raw_records: list[dict],
    nms_iou_thresh: float,
    score_thresh: float,
    device: torch.device,
) -> list[dict]:
    """Applies NMS per image for nms_iou_thresh, then filters by score >= score_thresh."""
    filtered_records = []
    for r in raw_records:
        boxes_np = r["raw_boxes"]
        scores_np = r["raw_scores"]
        img_h, img_w = r["img_h"], r["img_w"]

        if len(boxes_np) == 0:
            filtered_records.append({
                "image_id": r["image_id"],
                "image": r["image"],
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "gt_boxes": r["gt_boxes"],
            })
            continue

        boxes_t = torch.from_numpy(boxes_np).to(device=device, dtype=torch.float32)
        scores_t = torch.from_numpy(scores_np).to(device=device, dtype=torch.float32)

        keep_idx = nms(boxes_t, scores_t, nms_iou_thresh).cpu().numpy()
        kept_boxes = boxes_np[keep_idx].copy()
        kept_scores = scores_np[keep_idx].copy()

        mask = kept_scores >= score_thresh
        kept_boxes = kept_boxes[mask]
        kept_scores = kept_scores[mask]

        if len(kept_boxes) > 0:
            kept_boxes[:, [0, 2]] = np.clip(kept_boxes[:, [0, 2]], 0.0, float(img_w))
            kept_boxes[:, [1, 3]] = np.clip(kept_boxes[:, [1, 3]], 0.0, float(img_h))

        filtered_records.append({
            "image_id": r["image_id"],
            "image": r["image"],
            "boxes": kept_boxes,
            "scores": kept_scores,
            "gt_boxes": r["gt_boxes"],
        })

    return filtered_records


def save_detection_visualizations(
    raw_records: list[dict],
    vis_dir: str,
    vis_samples: int,
    nms_thresh: float,
    score_thresholds: list[float],
    device: torch.device,
) -> list[str]:
    """Saves side-by-side panels comparing score thresholds at fixed NMS."""
    if vis_samples <= 0 or not raw_records:
        return []

    out_dir = Path(vis_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    sample_raw = raw_records[:vis_samples]
    per_thresh_records = {
        sc: apply_nms_and_score_filter(sample_raw, nms_thresh, sc, device)
        for sc in score_thresholds
    }

    ncols = 3
    nrows = int(np.ceil(len(score_thresholds) / ncols))

    for idx in range(len(sample_raw)):
        img_id = sample_raw[idx]["image_id"]
        img_np = np.clip(sample_raw[idx]["image"].permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
        gt_boxes = sample_raw[idx]["gt_boxes"]

        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows))
        axes_flat = np.array(axes).reshape(-1)

        for ax_idx, ax in enumerate(axes_flat):
            if ax_idx >= len(score_thresholds):
                ax.axis("off")
                continue

            sc = score_thresholds[ax_idx]
            rec = per_thresh_records[sc][idx]
            ax.imshow(img_np)

            for gx1, gy1, gx2, gy2 in gt_boxes:
                ax.add_patch(
                    patches.Rectangle(
                        (gx1, gy1),
                        max(1.0, gx2 - gx1),
                        max(1.0, gy2 - gy1),
                        linewidth=2.0,
                        edgecolor="lime",
                        facecolor="none",
                    )
                )

            for (px1, py1, px2, py2), box_sc in zip(rec["boxes"], rec["scores"]):
                ax.add_patch(
                    patches.Rectangle(
                        (px1, py1),
                        max(1.0, px2 - px1),
                        max(1.0, py2 - py1),
                        linewidth=1.5,
                        edgecolor="darkorange",
                        facecolor="none",
                    )
                )
                ax.text(
                    px1,
                    max(0.0, py1 - 3.0),
                    f"{box_sc:.2f}",
                    color="white",
                    fontsize=7,
                    bbox=dict(facecolor="darkorange", alpha=0.75, pad=1, edgecolor="none"),
                )

            ax.set_title(f"NMS={nms_thresh:.2f}, score>={sc:.2f} (n={len(rec['boxes'])})")
            ax.axis("off")

        fig.suptitle(f"{img_id} — Green: GT | Orange: Predicted", fontsize=11)
        fig.tight_layout()

        save_path = out_dir / f"{img_id}_sweep.png"
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        saved_paths.append(str(save_path))

    return saved_paths


def build_model(model_name: str, device: torch.device):
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(MODEL_BUILDERS.keys())}.")
    model, _, _, _ = MODEL_BUILDERS[model_name].GetNetworkOptimizerCriterionAndScheduler(device, num_epochs=1)
    return model.to(device)


def _load_test_sample(test_dataset, test_idx: int, img_id: str, prop):
    if hasattr(prop, "idx"):
        return test_dataset[prop.idx]

    image_ids = getattr(test_dataset, "image_ids", None)
    if image_ids is not None:
        if img_id in image_ids:
            return test_dataset[image_ids.index(img_id)]
        stem = Path(str(img_id)).stem
        if stem in image_ids:
            return test_dataset[image_ids.index(stem)]

    try:
        return test_dataset[test_idx]
    except Exception:
        return test_dataset[img_id]


def run_test_evaluation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Part 3 test evaluation on device: {device}")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = build_model(args.model, device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded weights from: {weights_path}")

    proposals_data = LoadProposals(args.proposals)
    test_dataset = PotholesDataset(split="test", size=args.size)

    test_entries = [
        (img_id, prop)
        for img_id, prop in proposals_data.items()
        if getattr(prop, "split", None) == "test"
    ]
    if getattr(args, "limit", None):
        test_entries = test_entries[: args.limit]

    total_gt_potholes = 0
    covered_gt_potholes = 0
    raw_records = []

    with torch.no_grad():
        for test_idx, (img_id, prop) in enumerate(test_entries):
            img_tensor, target = _load_test_sample(test_dataset, test_idx, img_id, prop)
            img_tensor = img_tensor.to(device)
            _, img_h, img_w = img_tensor.shape

            gt_boxes = (
                target["boxes"].cpu().numpy().astype(np.float32)
                if isinstance(target, dict) and "boxes" in target
                else np.zeros((0, 4), dtype=np.float32)
            )
            total_gt_potholes += len(gt_boxes)

            prop_boxes = prop.proposals[: args.max_proposals]
            if isinstance(prop_boxes, torch.Tensor):
                prop_boxes_np = prop_boxes.cpu().numpy().astype(np.float32)
            else:
                prop_boxes_np = np.asarray(prop_boxes, dtype=np.float32)

            if len(prop_boxes_np) > 0 and len(gt_boxes) > 0:
                ious_gt = compute_iou_matrix(prop_boxes_np, gt_boxes)
                covered_gt_potholes += int(np.sum(np.max(ious_gt, axis=0) >= args.iou_thresh))

            if len(prop_boxes_np) == 0:
                raw_records.append({
                    "image_id": img_id,
                    "image": img_tensor.cpu(),
                    "img_h": img_h,
                    "img_w": img_w,
                    "raw_boxes": np.zeros((0, 4), dtype=np.float32),
                    "raw_scores": np.zeros((0,), dtype=np.float32),
                    "gt_boxes": gt_boxes,
                })
                continue

            boxes_tensor = torch.from_numpy(prop_boxes_np).to(device=device, dtype=torch.float32)
            batch_indices = torch.zeros((boxes_tensor.shape[0], 1), device=device, dtype=torch.float32)
            rois = torch.cat([batch_indices, boxes_tensor], dim=1)

            crops = roi_align(
                img_tensor.unsqueeze(0),
                rois,
                output_size=(128, 128),
                aligned=True,
            )

            probs_list = []
            batch_size = getattr(args, "batch_size", 256)
            for start in range(0, crops.shape[0], batch_size):
                batch_crops = crops[start : start + batch_size]
                logits = model(batch_crops)
                if logits.ndim == 2 and logits.shape[1] >= 2:
                    probs = torch.softmax(logits, dim=1)[:, 1]
                else:
                    probs = torch.sigmoid(logits.squeeze(-1))
                probs_list.append(probs.cpu().numpy().astype(np.float32))

            raw_scores_np = np.concatenate(probs_list, axis=0) if probs_list else np.zeros((0,), dtype=np.float32)

            raw_records.append({
                "image_id": img_id,
                "image": img_tensor.cpu(),
                "img_h": img_h,
                "img_w": img_w,
                "raw_boxes": prop_boxes_np,
                "raw_scores": raw_scores_np,
                "gt_boxes": gt_boxes,
            })

    nms_list = getattr(args, "nms_thresh_sweep", None) or DEFAULT_NMS_SWEEP
    score_list = getattr(args, "score_thresh_sweep", None) or DEFAULT_SCORE_SWEEP

    sweep_results = []
    for nms_t in nms_list:
        # AP summarises the whole precision-recall curve, so it is computed on ALL detections
        # that survive NMS (score >= 0). Filtering by score first would cut the curve short and
        # lower AP artificially. The score thresholds below give operating points
        # (TP/FP/FN, precision, recall) on that same curve.
        all_recs = apply_nms_and_score_filter(raw_records, nms_t, 0.0, device)
        ap_nms = compute_metrics_from_records(all_recs, iou_thresh=args.iou_thresh)["ap"]
        for score_t in score_list:
            recs = apply_nms_and_score_filter(raw_records, nms_t, score_t, device)
            metrics = compute_metrics_from_records(recs, iou_thresh=args.iou_thresh)
            metrics["ap"] = ap_nms
            sweep_results.append({
                "nms_iou_thresh": nms_t,
                "score_thresh": score_t,
                **metrics,
            })

    best_by_ap = max(sweep_results, key=lambda x: (x["ap"], x["recall"], x["precision"]))
    best_nms = best_by_ap["nms_iou_thresh"]
    high_prec_candidates = [
        r for r in sweep_results
        if r["nms_iou_thresh"] == best_nms and 0.70 <= r["score_thresh"] <= 0.90
    ] or sweep_results
    high_prec_row = max(high_prec_candidates, key=lambda x: (x["ap"], x["precision"]))

    proposal_recall = (covered_gt_potholes / total_gt_potholes) if total_gt_potholes > 0 else 0.0

    print("\n--- Part 3: Test Set Object Detection Results ---")
    print(f"Test images evaluated  : {len(test_entries)}")
    print(f"Total GT potholes      : {total_gt_potholes}")
    print(f"Proposal recall@{args.iou_thresh:.2f} : {100.0 * proposal_recall:.2f}% ({covered_gt_potholes}/{total_gt_potholes})")

    print("\n--- NMS x Score Threshold Sweep ---")
    print(f"{'NMS':>6} | {'Score':>6} | {'Dets':>6} | {'TP':>4} | {'FP':>6} | {'FN':>4} | {'Prec':>7} | {'Rec':>7} | {'AP':>7}")
    print("-" * 78)
    for row in sweep_results:
        print(
            f"{row['nms_iou_thresh']:>6.2f} | "
            f"{row['score_thresh']:>6.2f} | "
            f"{row['num_detections']:>6d} | "
            f"{row['tp']:>4d} | "
            f"{row['fp']:>6d} | "
            f"{row['fn']:>4d} | "
            f"{100.0 * row['precision']:>6.2f}% | "
            f"{100.0 * row['recall']:>6.2f}% | "
            f"{row['ap']:>7.4f}"
        )

    print(
        f"\nBest by AP           : NMS={best_by_ap['nms_iou_thresh']:.2f}, score={best_by_ap['score_thresh']:.2f} "
        f"-> AP={best_by_ap['ap']:.4f}, Prec={100.0 * best_by_ap['precision']:.2f}%, "
        f"Rec={100.0 * best_by_ap['recall']:.2f}%, TP/FP/FN={best_by_ap['tp']}/{best_by_ap['fp']}/{best_by_ap['fn']}"
    )
    print(
        f"Best in [0.70, 0.90] : NMS={high_prec_row['nms_iou_thresh']:.2f}, score={high_prec_row['score_thresh']:.2f} "
        f"-> AP={high_prec_row['ap']:.4f}, Prec={100.0 * high_prec_row['precision']:.2f}%, "
        f"Rec={100.0 * high_prec_row['recall']:.2f}%, TP/FP/FN={high_prec_row['tp']}/{high_prec_row['fp']}/{high_prec_row['fn']}"
    )

    saved_vis = save_detection_visualizations(
        raw_records,
        vis_dir=args.vis_dir,
        vis_samples=args.vis_samples,
        nms_thresh=best_nms,
        score_thresholds=VIS_SCORE_THRESHOLDS,
        device=device,
    )
    if saved_vis:
        print(f"Saved visual examples  : {', '.join(saved_vis)}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "weights": str(weights_path),
        "iou_thresh": args.iou_thresh,
        "proposal_recall": proposal_recall,
        "best_by_ap": best_by_ap,
        "best_high_precision_070_090": high_prec_row,
        "sweep_results": sweep_results,
        "visualizations": saved_vis,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved detection metrics to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained classifier as detector on test set.")
    parser.add_argument("--proposals", type=str, default="ss_quality_original.pt")
    parser.add_argument("--weights", type=str, default="resnet18_classifier.pth")
    parser.add_argument("--model", type=str, default="resnet18", choices=list(MODEL_BUILDERS.keys()))
    parser.add_argument("--size", type=int, nargs=2, default=None)
    parser.add_argument("--max_proposals", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--nms_iou_thresh", type=float, default=0.15)
    parser.add_argument("--nms_thresh_sweep", type=float, nargs="+", default=DEFAULT_NMS_SWEEP)
    parser.add_argument("--score_thresh", type=float, default=0.30)
    parser.add_argument("--score_thresh_sweep", type=float, nargs="+", default=DEFAULT_SCORE_SWEEP)
    parser.add_argument("--iou_thresh", type=float, default=0.5)
    parser.add_argument("--vis_samples", type=int, default=2)
    parser.add_argument("--vis_dir", type=str, default="figures/test_detections")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=str, default="results/test_ap_resnet18.json")
    return parser.parse_args()


if __name__ == "__main__":
    run_test_evaluation(parse_args())