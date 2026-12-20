"""experiments.py 에 적힌 실험을 같은 조건(같은 분할, 같은 시드)으로 돌려 실험 기록 표를 만든다.

    python scripts/run_experiments.py                       # 영상 단위 5-fold × 시드 3개
    python scripts/run_experiments.py --leave-out view      # 카메라 각도 하나를 통째로 빼고 학습 → 처음 보는 각도
    python scripts/run_experiments.py --leave-out subject   # 사람 한 명을 통째로 빼고 학습 → 처음 보는 사람
    python scripts/run_experiments.py --only E0             # 이름이 E0 으로 시작하는 실험만
    python scripts/run_experiments.py --force               # 이미 돌린 실험도 다시

이미 돌린 실험은 결과를 results/experiments/ 에 저장해 두고 다시 돌리지 않는다.
실험 설정, 시드, 영상 목록 중 하나라도 바뀌면 그 실험만 다시 돈다.

출력 (results/)
  experiments.md              실험 기록 표: 진단, 바꾼 것, 결과(평균 ± 표준편차), 해석  ← 보고서 실험 표의 원본
  experiments/<방식>__<실험>.json   실험 × 시드 × fold 별 원자료
  cm_<방식>_<실험>.png         혼동 행렬 (시드 합산)

채점 규칙: 각 fold 에서 '마지막 에폭' 모델로 검증 영상을 예측한다. 검증 정확도가 가장 높은 에폭을 고르면
검증 세트를 보고 고른 값이라 실제보다 높게 나온다. 여기서는 실험끼리 공정하게 비교하는 것이 목적이므로
에폭 수를 고정하고 마지막 값을 쓴다.
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from experiments import EXPERIMENTS  # noqa: E402
from har.io import list_videos  # noqa: E402
from har.models import build_model, count_params  # noqa: E402
from har.pipeline import (Exp, featurize, fit, latency_ms, predict_proba, score,  # noqa: E402
                          split_kfold, split_where, stack, train_stack)
from har.plots import plot_confusion  # noqa: E402

PROTOCOLS = {"kfold": "영상 단위 5-fold", "leave-view-out": "각도 제외", "leave-subject-out": "사람 제외",
             "leave-cond-out": "촬영 조건 제외"}
KEYS = ("win_acc", "win_f1", "vid_acc", "vid_f1")
LATER_FIELDS = {"augment": "", "class_weight": False, "windows": "all"}


def get_folds(videos, leave_out, seed):
    """[(fold 이름, train_idx, val_idx), ...]"""
    if leave_out:
        values = sorted({v[leave_out] for v in videos})
        if len(values) < 2:
            sys.exit(f"[중단] {leave_out} 값이 '{values[0]}' 하나뿐이라 빼고 학습할 수 없습니다. "
                     "파일명이 <사람>_<각도>_<조건>_<번호> 형식인지 확인하세요.")
        return [(f"{leave_out}={val}", *split_where(videos, leave_out, val)) for val in values]
    return [(f"fold{i}", tr, va) for i, (tr, va) in enumerate(split_kfold(videos, seed=seed))]


def run_one(exp, videos, leave_out, seeds):
    """실험 하나를 모든 시드와 fold 로 돌린다. 반환: 결과 dict (json 으로 저장할 수 있는 값만)."""
    C = len(config.CLASSES)
    feats = featurize(videos, exp)                           # 특징은 실험당 한 번만 계산
    feats_tr = featurize(videos, exp, split="train") if exp.windows == "rep_eval" else feats   # 학습용 (rep_eval 이면 전체 윈도우)
    feats_m = featurize(videos, exp, mirrored=True, split="train") if "mirror" in exp.augment else None
    D = next(f.shape[-1] for f in feats if len(f))
    cm_sum = np.zeros((C, C), dtype=int)
    rows = []
    for seed in seeds:
        P, Y, V = [], [], []
        for fold_name, tr, va in get_folds(videos, leave_out, seed):
            Xtr, ytr = train_stack(videos, feats_tr, tr, exp, feats_m)
            Xva, yva, vva = stack(videos, feats, va)
            out = fit(exp, Xtr, ytr, Xva, yva, C, seed)
            p = predict_proba(out["model"], Xva, out["mu"], out["sd"])
            m = score(p, yva, vva, C)
            rows.append({"seed": seed, "fold": fold_name, **{k: m[k] for k in KEYS}})
            P.append(p); Y.append(yva); V.append(vva)
        m = score(np.concatenate(P), np.concatenate(Y), np.concatenate(V), C)   # 모든 fold 의 검증 예측을 합쳐 채점
        rows.append({"seed": seed, "fold": "all", **{k: m[k] for k in KEYS}})
        cm_sum += m["cm_win"]
    model = build_model(exp.model, exp.seq_len, D, C)
    return {"rows": rows, "cm": cm_sum.tolist(), "D": int(D), "params": count_params(model),
            "latency_ms": round(latency_ms(model, exp.seq_len, D), 3)}


def mean_std(result, key):
    vals = np.array([r[key] for r in result["rows"] if r["fold"] == "all"]) * 100
    return f"{vals.mean():.1f} ± {vals.std():.1f}"


def group_means(result):
    """빠진 그룹(각도, 사람)별 윈도우 정확도 평균 (%)."""
    groups = {}
    for r in result["rows"]:
        if r["fold"] != "all":
            groups.setdefault(r["fold"], []).append(r["win_acc"])
    return {g: float(np.mean(v)) * 100 for g, v in groups.items()}


def cell(text):
    return str(text).replace("|", "/").replace("\n", " ").strip() or "–"


def write_table(cache_dir, out_path):
    """저장된 결과를 모아 실험 기록 표(마크다운)를 만든다."""
    results = {}
    for proto in PROTOCOLS:
        for item in EXPERIMENTS:
            f = cache_dir / f"{proto}__{item['exp'].name}.json"
            if f.exists():
                results[(proto, item["exp"].name)] = json.loads(f.read_text(encoding="utf-8"))
    protos = [p for p in PROTOCOLS if any(k[0] == p for k in results)]
    head = ["실험", "진단 (앞 결과에서 찾은 문제)", "바꾼 것", "설정"]
    for p in protos:
        head += [f"{PROTOCOLS[p]}: 윈도우 정확도(%)", f"{PROTOCOLS[p]}: macro-F1(%)"]
    head.append("해석 · 다음")
    lines = ["# 실험 기록", "",
             "숫자는 시드별 값의 평균 ± 표준편차. 모든 분할은 영상 단위이며 테스트 영상은 쓰지 않았다.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for item in EXPERIMENTS:
        e = item["exp"]
        window = e.seq_len * e.frame_step / config.FPS
        setting = f"{e.model}, 좌표 {e.keypoints}, 특징 {e.features}, 윈도우 {window:.1f}초" + (", 표준화" if e.standardize else "") \
            + (", 좌우 반전 증강" if "mirror" in e.augment else "") + (", 클래스 가중치" if e.class_weight else "") \
            + {"all": "", "rep_eval": ", 채점은 반복이 담긴 윈도우만", "rep": ", 학습과 채점 모두 반복이 담긴 윈도우만"}[e.windows]
        row = [e.name, cell(item["diagnosis"]), cell(item["change"]), setting]
        for p in protos:
            r = results.get((p, e.name))
            row += [mean_std(r, "win_acc"), mean_std(r, "win_f1")] if r else ["–", "–"]
        row.append(cell(item["interpretation"]))
        lines.append("| " + " | ".join(row) + " |")
    for p in protos:
        if p == "kfold":
            continue
        lines += ["", f"## {PROTOCOLS[p]}: 빠진 그룹별 윈도우 정확도(%)", ""]
        names = sorted({g for (pp, _), r in results.items() if pp == p for g in group_means(r)})
        lines += ["| 실험 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for item in EXPERIMENTS:
            r = results.get((p, item["exp"].name))
            if r:
                gm = group_means(r)
                lines.append(f"| {item['exp'].name} | " + " | ".join(f"{gm[g]:.1f}" if g in gm else "–" for g in names) + " |")
    lines += ["", "## 모델 크기", "", "| 실험 | 입력 (L × D) | 파라미터 수 | 추론 시간(ms, CPU, 윈도우 1개) |", "|---|---|---|---|"]
    for item in EXPERIMENTS:
        r = next((results[k] for k in results if k[1] == item["exp"].name), None)
        if r:
            lines.append(f"| {item['exp'].name} | {item['exp'].seq_len} × {r['D']} | {r['params']:,} | {r['latency_ms']:.2f} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--only", default="", help="쉼표로 구분한 실험 이름 접두사 (예: E0,E2)")
    ap.add_argument("--leave-out", default="", choices=["", "subject", "view", "cond"])
    ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    ap.add_argument("--force", action="store_true", help="저장된 결과가 있어도 다시 돌린다")
    a = ap.parse_args()

    names = [item["exp"].name for item in EXPERIMENTS]
    if len(set(names)) != len(names):
        sys.exit("experiments.py 에 이름이 같은 실험이 있습니다.")
    protocol = f"leave-{a.leave_out}-out" if a.leave_out else "kfold"
    seeds = [int(s) for s in a.seeds.split(",")]
    only = [s for s in a.only.split(",") if s]
    root = config.set_data_root(a.data_root)
    videos = list_videos(root / "raw_keypoints", config.CLASSES)
    if not videos:
        sys.exit(f"{root / 'raw_keypoints'} 에 키포인트 파일이 없습니다.")
    cache_dir = config.RESULT_DIR / "experiments"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"방식: {PROTOCOLS[protocol]} | 영상 {len(videos)}개 | 시드 {seeds}\n")

    for item in EXPERIMENTS:
        exp = item["exp"]
        if only and not any(exp.name.startswith(o) for o in only):
            continue
        # 나중에 추가한 설정(augment, class_weight)은 기본값일 때 키에서 빼서, 그 전에 저장한 결과를 그대로 쓴다
        key = {"config": {k: v for k, v in asdict(exp).items()
                          if k != "note" and not (k in LATER_FIELDS and v == LATER_FIELDS[k])}, "seeds": seeds,
               "classes": list(config.CLASSES), "videos": [v["video_id"] for v in videos]}
        f = cache_dir / f"{protocol}__{exp.name}.json"
        old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        if old and old["key"] == key and not a.force:
            result, status = old, "저장된 결과"
        else:
            result = {"key": key, **run_one(exp, videos, a.leave_out, seeds)}
            f.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            plot_confusion(np.array(result["cm"]), config.CLASSES, config.RESULT_DIR / f"cm_{protocol}_{exp.name}.png",
                           f"{exp.name} ({protocol}, window-level, {len(seeds)} seeds)")
            status = "새로 실행"
        print(f"{exp.name:22s} 윈도우 정확도 {mean_std(result, 'win_acc')} | macro-F1 {mean_std(result, 'win_f1')} | "
              f"영상 정확도 {mean_std(result, 'vid_acc')}   [{status}]")
        if a.leave_out:
            print("    " + ", ".join(f"{g} {v:.1f}" for g, v in group_means(result).items()))

    write_table(cache_dir, config.RESULT_DIR / "experiments.md")
    print(f"\n실험 기록 표: {config.RESULT_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
