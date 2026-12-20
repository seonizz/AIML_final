"""README.md 의 결과 요약 부분을 results/ 의 최신 수치로 다시 쓴다.

    python scripts/update_readme.py

README 의 <!-- RESULTS:START --> 와 <!-- RESULTS:END --> 사이만 바꾼다. 나머지는 건드리지 않는다.
수치를 손으로 옮겨 적다가 README 와 실제 결과가 달라지는 일을 막기 위함이다.
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
KP = {"raw": "후처리 없는 좌표", "provided": "제공 후처리 좌표", "clean": "후처리(S1~S3)한 좌표", "target": "후처리(S1~S4)한 좌표"}


def load(name):
    p = config.RESULT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build(name="baseline_mlp") -> str:
    val, test = load(f"summary_val_{name}.json"), load(f"summary_test_{name}.json")
    if val is None:
        return "아직 결과가 없습니다. `python scripts/run_baseline.py` 를 실행하면 이 부분이 채워집니다."
    out = [f"자동 생성: `scripts/update_readme.py` ({date.today().isoformat()})", ""]

    meta_path = config.DATA_ROOT / "metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        tab = pd.crosstab(meta["class"], meta["split"]).reindex(columns=["train", "val", "test"], fill_value=0)
        sec = meta.groupby("class")["seconds"].sum().round(0).astype(int)
        out += ["**데이터** (영상 수. 분할은 영상 단위)", "", "| 클래스 | train | val | test | 전체 길이(초) |", "|---|---|---|---|---|"]
        out += [f"| {c} | {r['train']} | {r['val']} | {r['test']} | {sec[c]} |" for c, r in tab.iterrows()]
        out += [f"| 합계 | {tab['train'].sum()} | {tab['val'].sum()} | {tab['test'].sum()} | {sec.sum()} |", ""]

    out += [f"**베이스라인 MLP** (입력: {KP.get(val.get('keypoints'), val.get('keypoints'))} 99차원 × 30프레임 윈도우)", "",
            "| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |", "|---|---|---|---|---|---|"]
    for label, m in (("검증 (val)", val), ("테스트 (학습에 쓰지 않은 영상)", test)):
        if m:
            out.append(f"| {label} | {m['n_videos']} | {m['n_windows']} | {m['win_acc']:.3f} | {m['win_f1']:.3f} | {m['vid_acc']:.3f} |")
    finals = [f.stem.removeprefix("summary_val_") for f in sorted(config.RESULT_DIR.glob("summary_val_final_*.json"))]
    for i, final_name in enumerate(finals):     # 실험으로 정한 모델 (p3_train.py --name final_...). 이름순으로 마지막이 최종
        fv, ft = load(f"summary_val_{final_name}.json"), load(f"summary_test_{final_name}.json")
        last = i == len(finals) - 1
        title = "최종 모델" if last else ("서술형 평가(12/17) 시점의 최종 모델" if i == 0 else "평가 이후 중간 모델")
        out += ["", f"**{title}** `{final_name}` ({fv['model']}, 특징 {fv['features']}. 실험 과정은 `results/experiments.md`)", "",
                "| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |", "|---|---|---|---|---|---|"]
        rep = load(f"summary_test_{final_name}_rep.json")   # p4_evaluate.py --rep-only: 반복의 극점이 담긴 윈도우만 다시 채점
        for label, m in (("검증 (val)", fv), ("테스트 (학습에 쓰지 않은 영상)", ft), ("테스트, 반복이 담긴 윈도우만", rep)):
            if m:
                out.append(f"| {label} | {m['n_videos']} | {m['n_windows']} | {m['win_acc']:.3f} | {m['win_f1']:.3f} | {m['vid_acc']:.3f} |")
        if last and ft and rep is None and len(finals) > 1:
            out += ["", "이 모델은 반복의 극점이 담긴 윈도우만으로 학습하고 채점했다 (실험 E11, E12). 위 모델들의 같은 기준 결과는 '테스트, 반복이 담긴 윈도우만' 줄이다."]
        if ft and last:
            out += ["", f'최종 모델의 테스트 혼동 행렬', "", f'<img src="results/cm_test_{final_name}.png" width="330">']
    extra = config.RESULT_DIR / "test_extra_s2.md"
    if extra.exists():                          # 학습에 없는 사람의 영상 (scripts/eval_extra_test.py)
        rows = [ln for ln in extra.read_text(encoding="utf-8").splitlines() if ln.startswith("|")]
        out += ["", "**다른 사람(s2) 영상** (학습에 없는 사람·장소. 평가 이후 추가. O/X 는 영상 단위 예측, 괄호는 확신도)", ""] + rows[:rows.index("| 모델 | 맞힌 영상 |")] \
            + ["", "s2 영상은 실패 원인을 찾는 데 썼으므로(E6) 독립된 테스트 점수가 아니다. `data/extra_test_s2/README.md`"]
    extra = config.RESULT_DIR / "test_extra_d4.md"
    if extra.exists():                          # 얕게만 더 찍은 영상 (12/20)
        rows = [ln for ln in extra.read_text(encoding="utf-8").splitlines() if ln.startswith("|")]
        out += ["", "**얕게 추가 영상(d4)** (본인, 학습과 같은 방, 다른 날. 12/20 추가. 모델은 이 영상을 보기 전에 정한 그대로)", ""] + rows[:rows.index("| 모델 | 맞힌 영상 |")] \
            + ["", "1~2회만 담은 짧은 구간이다. 2초보다 짧은 영상은 3초 윈도우 모델이 판정하지 못한다. `data/extra_test_d4/README.md`"]
    if test is None:
        out += ["", "테스트 영상(`data/test_keypoints/`)이 아직 없어 검증 결과만 있다."]
    m = test or val
    out += ["", f"베이스라인의 클래스별 지표 ({'테스트' if test else '검증'}, 윈도우 단위)", "", "| 클래스 | precision | recall | F1 | 윈도우 수 |", "|---|---|---|---|---|"]
    for c, r in m["per_class"].items():
        if r["support"]:
            out.append(f"| {c} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
        else:                                   # 이 평가에 해당 클래스의 영상이 없으면 지표를 계산할 수 없다
            out.append(f"| {c} | – | – | – | 0 |")

    out += ["", "학습 곡선"]
    out += ["", f'<img src="results/curve_{name}.png" width="640">', "", "혼동 행렬 (행 = 정답, 열 = 예측, 숫자 = 윈도우 수)", ""]
    imgs = [f'<img src="results/cm_val_{name}.png" width="330">']
    if test:
        imgs.append(f'<img src="results/cm_test_{name}.png" width="330">')
    out.append(" ".join(imgs))
    if (config.RESULT_DIR / "postprocess_quality.png").exists():
        out += ["", "후처리 전후 떨림 (점 하나 = 영상 하나, 대각선 아래 = 떨림 감소)", "",
                '<img src="results/postprocess_quality.png" width="330">']
    out += ["", f"자세한 수치: [`results/summary_val_{name}.md`](results/summary_val_{name}.md)"
            + (f", [`results/summary_test_{name}.md`](results/summary_test_{name}.md), "
               f"[`results/test_{name}.csv`](results/test_{name}.csv) (영상별 예측)" if test else "")]
    if (config.RESULT_DIR / "experiments.md").exists():
        out += ["", "실험 기록 (진단, 바꾼 것, 결과, 해석): [`results/experiments.md`](results/experiments.md)"]
    return "\n".join(out)


def main():
    config.set_data_root(config.DATA_ROOT)
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit("README.md 에 RESULTS 표시가 없습니다.")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{build()}\n{END}{tail}", encoding="utf-8")
    print(f"README.md 의 결과 요약을 갱신했습니다: {path}")


if __name__ == "__main__":
    main()
