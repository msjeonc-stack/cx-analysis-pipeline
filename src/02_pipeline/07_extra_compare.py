"""추가 데이터 배정 결과(07_extra_assign.py가 만든 assigned.parquet)와 골드셋을 비교해 일치율·Wilson 구간을 계산함. 사전 버전, 검증 전.

팀원이 만든 07_extra.py의 compare 골격(미구현)을 대신하는 별도 파일임. 기존 파일·동결 항목은 수정하지 않음.
지표는 결과를 보기 전에 팀 문서(ONBOARDING_TEAMMATE.md 8-6)의 사전 지정을 따라 고정함:
- 공통 주 지표: 재배정 후 코드 일치(분모=코드가 배정된 건) + Wilson 95%. 판정: 사용 가능=점추정 75% 이상 + 하한 70% 이상 / 조건부=점추정 70~75% 또는 하한 미달 / 미달=70% 미만
- 보조: 노이즈를 오답으로 센 일치(분모=골드 전체), 정답이 A 대분류 코드인 건만의 코드 일치·A 대분류 일치·B 코드로 배정된 비율(오배정 신호),
  정답 C98·C99 비율과 이를 제외한 민감도(사후 분석 표기), 노이즈 비율, 정답 코드별 표
- 결과를 본 뒤 지표를 바꾸지 않음. 골드셋 코드 이름이 코드북 v5 24개 밖이면 중단함.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--assigned", required=True, help="07_extra_assign.py가 만든 assigned.parquet")
ap.add_argument("--gold", required=True)
ap.add_argument("--gold-key-col", default="통화ID", help="골드셋에서 assigned의 통화ID와 연결되는 열")
ap.add_argument("--gold-code-col", default="최종 코드(v5)")
ap.add_argument("--data-csv", help="(선택) 어댑터 규격 입력 CSV. 기존 17,642통화와 텍스트가 같은 통화를 찾아 민감도로 보고")
ap.add_argument("--gold-origid-col", default="", help="(선택) 골드셋의 원래ID 열. 입력 CSV의 원래ID와 일치 여부를 점검")
ap.add_argument("--kind", default="(미기재)", help="라벨 종류 표기 예: 라벨러 2명 합의")
a = ap.parse_args()

STEP = f"20_extra_{a.name}"
OUT = pc.step_dir(STEP)
t2c, codes = pc.v5_topic_codes()

r = pd.read_parquet(a.assigned)
r["key"] = r["통화ID"].astype(str)
G = pd.read_csv(a.gold, encoding="utf-8-sig", dtype=str, keep_default_na=False)
G["key"] = G[a.gold_key_col].astype(str)
G["exp"] = G[a.gold_code_col].str.strip()
bad = sorted(set(G.exp) - set(codes))
if bad:
    print("중단: 코드북 v5에 없는 골드 코드:", bad)
    sys.exit(1)
assert G.key.is_unique, "골드셋 키 중복"
missing = sorted(set(G.key) - set(r.key))
if missing:
    print("중단: 배정 결과에 없는 골드 키", len(missing), "건")
    sys.exit(1)

J = G[["key", "exp"]].merge(r, on="key", how="left")
J["assigned"] = J.code_v5 != ""
J["gold_area"] = J.exp.map(pc.area)
J["match"] = J.assigned & (J.code_v5 == J.exp)
J["area_match"] = J.assigned & (J.area == J.gold_area)

# 원래ID 일치 점검, 기존 데이터와 텍스트 중복 점검(선택)
notes = {}
if a.data_csv:
    D = pd.read_csv(a.data_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if a.gold_origid_col and "원래ID" in D.columns:
        m = D.drop_duplicates("통화ID").set_index("통화ID")["원래ID"]
        gm = G.set_index("key")[a.gold_origid_col]
        notes["origid_mismatch_n"] = int(sum(m.get(k) != v for k, v in gm.items()))
    import hashlib
    d2 = D.copy()
    d2["문장번호"] = pd.to_numeric(d2["문장번호"])
    d2 = d2.sort_values(["통화ID", "문장번호"])
    docs = d2.groupby("통화ID", sort=False)["text"].apply(lambda s: " ".join(s.fillna("").astype(str)))
    _, base_docs, _ = pc.load_calls()
    bh = {hashlib.sha256(x.encode()).hexdigest() for x in base_docs}
    dup_keys = {str(k) for k, v in docs.items() if hashlib.sha256(v.encode()).hexdigest() in bh}
    J["dup_with_existing"] = J.key.isin(dup_keys)
    notes["dup_with_existing_in_gold_n"] = int(J.dup_with_existing.sum())
    notes["dup_with_existing_in_data_n"] = int(len(dup_keys))


def wil(k, n):
    lo, hi = pc.wilson(k, n) if n else (None, None)
    return {"k": int(k), "n": int(n), "pct": round(100 * k / n, 1) if n else None, "wilson_lo": lo, "wilson_hi": hi}


def verdict(k, n):
    if n == 0:
        return "산출 불가"
    p = 100 * k / n
    lo = pc.wilson(k, n)[0]
    if p >= 75 and lo >= 70:
        return "사용 가능"
    if p >= 70 or p >= 75:
        return "조건부"
    return "미달"


n_gold = len(J)
na = int(J.assigned.sum())
res = {"meta": {"name": a.name, "label_kind": a.kind, "n_gold": int(n_gold), "gold_code_kinds": int(J.exp.nunique()), "note": "재학습 없음, 지표는 결과 보기 전에 고정, 검증 전 사전 버전", **notes}}
res["main_match_of_assigned"] = {**wil(int(J.match.sum()), na), "verdict": verdict(int(J.match.sum()), na)}
res["match_of_all_noise_as_wrong"] = {**wil(int(J.match.sum()), n_gold), "verdict": verdict(int(J.match.sum()), n_gold)}
res["noise"] = {"unassigned_n": int((~J.assigned).sum()), "unassigned_pct": round(100 * float((~J.assigned).mean()), 1)}
res["area_match_of_assigned"] = wil(int(J.area_match.sum()), na)

A = J[J.gold_area == "A"]
aa = int(A.assigned.sum())
res["gold_A_only"] = {"n": int(len(A)), "assigned_n": aa, "code_match_of_assigned": {**wil(int(A.match.sum()), aa), "verdict": verdict(int(A.match.sum()), aa)},
                      "A_area_of_assigned": wil(int((A.area == "A").sum()), aa),
                      "assigned_to_B_code": wil(int((A.area == "B").sum()), aa),
                      "unassigned_n": int((~A.assigned).sum())}
Z = J[J.gold_area == "Z"]
res["gold_C98_C99"] = {"n": int(len(Z)), "share_of_gold_pct": round(100 * len(Z) / n_gold, 1), "unassigned_n": int((~Z.assigned).sum()),
                       "assigned_area_counts": {k: int(v) for k, v in Z.loc[Z.assigned, "area"].value_counts().items()}}
E = J[J.gold_area != "Z"]
ea = int(E.assigned.sum())
res["sensitivity_excl_C98_C99_post_hoc"] = {"n_gold": int(len(E)), "assigned_n": ea, **wil(int(E.match.sum()), ea), "note": "사후 분석(관대한 해석), 주 지표 아님"}
if "dup_with_existing" in J:
    X = J[~J.dup_with_existing]
    xa = int(X.assigned.sum())
    res["sensitivity_excl_dup_with_existing_post_hoc"] = {"n_gold": int(len(X)), "assigned_n": xa, **wil(int(X.match.sum()), xa)}

by = []
for c, s in J.groupby("exp"):
    by.append({"gold_code": c, "n": int(len(s)), "assigned": int(s.assigned.sum()), "match": int(s.match.sum())})
res["by_gold_code"] = by
pairs = J[J.assigned & (J.code_v5 != J.exp)].groupby(["exp", "code_v5"]).size().sort_values(ascending=False).head(10)
res["top_confusions_gold_to_pred"] = [{"gold": k[0], "pred": k[1], "n": int(v)} for k, v in pairs.items()]
res["pred_code_counts_on_gold"] = {k: int(v) for k, v in J.loc[J.assigned, "code_v5"].value_counts().items()}

cols = ["key", "exp", "code_v5", "topic_id_orig", "topic_id_reassigned", "reassign_source", "cos_max_all", "n_tokens_kept", "match"] + (["dup_with_existing"] if "dup_with_existing" in J else [])
J[cols].rename(columns={"key": "통화ID(또는 검토ID)"}).to_csv(OUT / "compare_rows.csv", index=False, encoding="utf-8-sig")
(OUT / "compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
