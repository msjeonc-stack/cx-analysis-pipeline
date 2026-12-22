"""07 단계 7: 골드셋 평가 표 재생성(사전 버전, 검증 전). 동결 입력(합의 라벨·재라벨링 라벨)을 읽기만 하고, 파이프라인이 새로 만든 코드 배정·C32 후보와 비교해
기존 표(04_threshold_first250.csv, 04_eval150_relabeled_summary.csv, 04_eval150_relabeled_strata.csv)와 대조함. 기존 표는 덮어쓰지 않고 _pipeline_run/07_eval_tables/에 씀.
- 첫 250건: 합의 라벨(v4.1 -> v5, C28 -> C20), 재배정 후 코드 일치(코드 있는 건 기준) Wilson 95%. 라벨 종류: 라벨러 2명 독립 후 합의(골드).
- 새 표본 150건: 에이전트 초안 + 사람 1명 재라벨링 최종 라벨(골드 아님). 재배정 후 코드 일치, 층별, 대분류(A/B/Z), C32 후보 재현율·정밀도.
- 판정(확정 기준, 사용자 2026-11-05): 점추정 75% 이상 + Wilson 하한 70% 이상 = 사용 가능, 점추정 70~75% = 조건부, 70% 미만 = 미달 (점추정 75% 이상이나 하한 70% 미만은 조건부).
통화ID·원문은 출력하지 않음.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import pipeline_common as pc
t0 = time.time()
out = pc.step_dir("07_eval_tables")
R = pd.read_parquet(pc.RUN / "05_code_map" / "assign_codes.parquet").set_index("통화ID")
C32 = pd.read_parquet(pc.RUN / "06_c32_flag" / "c32_flags_all.parquet").set_index("통화ID").candidate
T4 = pc.T4


def verdict(k, n):
    if n == 0: return "산출 불가"
    p = 100 * k / n; lo, _ = pc.wilson(k, n)
    if p >= 75 and lo >= 70: return "사용 가능"
    if p >= 75: return "조건부(하한 70% 미만)"
    if p >= 70: return "조건부(점추정 70~75%)"
    return "미달"


rows = []
def add(set_, item, new, base, tol, unit="건"):
    d = None if base is None else new - base
    ok = None if base is None else abs(d) <= tol
    rows.append({"set": set_, "item": item, "new": new, "baseline": base, "diff": d, "tolerance": tol, "unit": unit, "ok": ok})

tolc = pc.IDENT["eval_match_abs_diff"]
# ---- 첫 250건 ----
g = pd.read_csv(T4 / "04_eval_consensus_labels.csv", encoding="utf-8-sig")
g["gold"] = g["최종 코드 ID"].replace({"C28": "C20"})
code = g.통화ID.map(R.code_v5_reassigned).fillna("")
has = code != ""
k, n = int((code[has] == g.gold[has]).sum()), int(has.sum())
lo, hi = pc.wilson(k, n)
b = pd.read_csv(T4 / "04_threshold_first250.csv", encoding="utf-8-sig")
b = b[b.family.str.startswith("합의") & (b.threshold == 0.7)].iloc[0]
add("첫250(합의 라벨, 골드)", "재배정 후 코드 일치: 코드 있는 건 수", n, int(b.overall_n_with_code), tolc)
add("첫250(합의 라벨, 골드)", "재배정 후 코드 일치: 일치 건 수", k, int(b.overall_match), tolc)
add("첫250(합의 라벨, 골드)", "일치율 %", round(100 * k / n, 1), float(b.overall_pct), 0.5, "%p")
add("첫250(합의 라벨, 골드)", "Wilson 하한 %", lo, float(b.overall_lo), 0.5, "%p")
first = {"n": n, "k": k, "pct": round(100 * k / n, 1), "lo": lo, "hi": hi, "verdict_mechanical": verdict(k, n)}
# ---- 새 150건 ----
f = pd.read_csv(T4 / "04_eval150_relabeled_final_labels.csv", encoding="utf-8-sig")
f["mine"] = f.통화ID.map(R.code_v5_reassigned).fillna("")
f["flag"] = f.통화ID.map(C32).fillna(False).astype(bool)
has = f.mine != ""
k, n = int((f.mine[has] == f.new_code[has]).sum()), int(has.sum())
lo, hi = pc.wilson(k, n)
sm = pd.read_csv(T4 / "04_eval150_relabeled_summary.csv", encoding="utf-8-sig")
row = sm[sm.iloc[:, 1].str.contains("재배정 후 코드\(v5", regex=True) & sm.iloc[:, 0].str.startswith("A")].iloc[0]
add("새150(재라벨링, 골드 아님)", "재배정 후 코드 일치: 코드 있는 건 수", n, int(row["n"]), tolc)
add("새150(재라벨링, 골드 아님)", "재배정 후 코드 일치: 일치 건 수", k, int(row.iloc[3]), tolc)
add("새150(재라벨링, 골드 아님)", "일치율 %", round(100 * k / n, 1), float(row.iloc[4]), 0.5, "%p")
add("새150(재라벨링, 골드 아님)", "Wilson 하한 %", lo, float(row.iloc[5]), 0.5, "%p")
ok_major = int((f.mine[has].map(pc.area) == f.new_code[has].map(pc.area)).sum())
mj = sm[sm.iloc[:, 1].str.startswith("대분류")].iloc[0]
add("새150(재라벨링, 골드 아님)", "대분류(A/B/Z) 일치 건 수", ok_major, int(mj.iloc[3]), tolc)
same = int((f.mine == f.code_v5_reassigned.fillna("")).sum())
add("새150(재라벨링, 골드 아님)", "통화별 코드 배정이 기존과 같은 건 수(150건 중)", same, 150, tolc)
c32 = f.new_code == "C32"
add("새150(재라벨링, 골드 아님)", "C32 후보 표시 중 실제 C32(건)", int((f.flag & c32).sum()), 15, tolc)
add("새150(재라벨링, 골드 아님)", "후보 표시 건 수", int(f.flag.sum()), 23, tolc)
add("새150(재라벨링, 골드 아님)", "C32 최종 건 수", int(c32.sum()), 19, tolc)
# 층별
st = pd.read_csv(T4 / "04_eval150_relabeled_strata.csv", encoding="utf-8-sig")
srows = []
for s_, gg in f.groupby("stratum"):
    h = gg.mine != ""
    kk, nn = int((gg.mine[h] == gg.new_code[h]).sum()), int(h.sum())
    bb = st[st.iloc[:, 0] == s_]
    bk = int(bb.iloc[0, 3]) if len(bb) and not pd.isna(bb.iloc[0, 3]) else 0
    add("새150 층별", f"층 '{s_}' 일치 건 수(코드 있는 {nn}건 중)", kk, bk, tolc)
    srows.append({"stratum": s_, "n": len(gg), "n_with_code": nn, "match": kk, "pct": round(100 * kk / nn, 1) if nn else None, "wilson": pc.wilson(kk, nn) if nn else None})
new150 = {"n": n, "k": k, "pct": round(100 * k / n, 1), "lo": lo, "hi": hi, "verdict_mechanical": verdict(k, n)}
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(out / "eval_compare.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(srows).to_csv(out / "eval150_strata.csv", index=False, encoding="utf-8-sig")
pc.write_status("07_eval_tables", {"first250": first, "new150": new150, "n_compare_rows": int(len(cmp_)), "n_mismatch": int((cmp_.ok == False).sum()),
                                   "label_types": {"first250": "라벨러 2명 독립 후 합의(골드)", "new150": "에이전트 초안 + 사람 1명 재라벨링(골드 아님)"}, "seconds": round(time.time() - t0, 1)})
print(cmp_.to_string())
