"""추가 데이터를 저장 모델로 배정(재학습 없음)하고 도메인 이동 지표와 일치율을 계산함. 사전 버전, 검증 전.

팀원이 만든 07_extra.py의 assign·compare 골격(미구현)을 대신하는 별도 파일임. 기존 파일·동결 항목은 수정하지 않음.
입력: 어댑터 규격 CSV(통화ID, 문장번호, 화자, text). 통화 하나의 발화를 공백 한 칸으로 이어 붙여 KURE-v1(전체 길이 max_seq, 동결)로 임베딩하고
pipeline_common.assign_new_calls(저장 모델, 노이즈 재배정 합의 규칙·코사인 0.70 동결)로 토픽을 배정한 뒤 코드북 v5 코드로 바꿈.
C32 후보 규칙은 통화 하단 발화 구조가 필요해 발화 1개짜리 입력에는 적용하지 않음.

가상데이터 판정 지표(결과 보기 전에 고정, --labels 지정 시):
- A·B형(IN_SCOPE): 재배정 후 코드 일치(분모=코드가 배정된 건) + Wilson 95%, 배정률
- C형(AMBIGUOUS): 주 코드 일치, 보조 코드까지 인정한 일치는 따로 표기
- D형(OUT_OF_SCOPE): 미배정(노이즈) 비율(높을수록 좋음), 코드로 배정된 건 중 B 대분류 비율
- 공통 주 판정: A·B·C 전체의 주 코드 일치(분모=배정된 건), 사용 가능=점추정 75% 이상 + 하한 70% 이상 / 조건부=점추정 70~75% 또는 하한 미달 / 미달=70% 미만
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--data", required=True, help="어댑터 규격 CSV(통화ID, 문장번호, 화자, text)")
ap.add_argument("--labels", help="(선택) 정답 열이 있는 CSV. 가상데이터 규격")
ap.add_argument("--label-id-col", default="test_id")
ap.add_argument("--label-code-col", default="expected_topic")
ap.add_argument("--label-secondary-col", default="secondary_topic")
ap.add_argument("--label-group-col", default="test_type")
ap.add_argument("--label-status-col", default="expected_status")
ap.add_argument("--device", default="auto")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--kiwi-workers", type=int, default=8)
a = ap.parse_args()

STEP = f"20_extra_{a.name}"
OUT = pc.step_dir(STEP)
t0 = time.time()
T = {}


def lap(k):
    T[k] = round(time.time() - t0, 1)


# 1) 입력 조립(07_extra.assemble과 같은 방식: 통화ID·문장번호 정렬 후 공백 한 칸)
d = pd.read_csv(a.data, encoding="utf-8-sig", dtype=str, keep_default_na=False)
for c in ["통화ID", "문장번호", "화자", "text"]:
    assert c in d.columns, f"필수 열 없음: {c}"
d["문장번호"] = pd.to_numeric(d["문장번호"])
d = d.sort_values(["통화ID", "문장번호"])
g = d.groupby("통화ID", sort=False)["text"]
ids = g.size().index.values
docs = g.apply(lambda s: " ".join(s.fillna("").astype(str))).tolist()
n = len(docs)
lap("assemble")

# 2) 임베딩(동결: KURE-v1, max_seq_length). CPU는 fp32
import torch
from sentence_transformers import SentenceTransformer

F = pc.FROZEN["embedding"]
dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
dtype = torch.float16 if dev == "cuda" else torch.float32
m = SentenceTransformer(F["model"], device=dev, model_kwargs={"torch_dtype": dtype})
m.max_seq_length = F["max_seq_length"]
emb = m.encode(docs, batch_size=a.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
lap("embed")

# 3) 저장 모델로 배정(재학습 없음) + 토픽 중심과의 최대 코사인(전 통화)
tr = pc.read_status("03_bertopic_train")
mdir = pc.ROOT / tr["model_dir"]
toks_raw = pc.kiwi_tokens(docs, a.kiwi_workers)
r = pc.assign_new_calls(mdir, emb, toks_raw)
bt, centers, vocab = pc.load_model(mdir)
kept, _ = pc.filter_tokens(toks_raw, keep_vocab=vocab)
cos = emb @ centers.T
r.insert(0, "통화ID", ids)
r["cos_max_all"] = cos.max(1)
r["cos_top_topic_all"] = cos.argmax(1)
r["n_tokens_kept"] = [len(x.split()) for x in kept]
t2c, codes = pc.v5_topic_codes()
codeof = lambda t: np.array([t2c.get(int(x), "") if x >= 0 else "" for x in t], object)
r["code_v5_orig"] = codeof(r.topic_id_orig.values)
r["code_v5"] = codeof(r.topic_id_reassigned.values)
r["area"] = [pc.area(c) if c else "" for c in r.code_v5]
lap("assign")

# 4) 도메인 이동 지표
assigned = r.code_v5 != ""
dist = r.loc[assigned, "code_v5"].value_counts()
shift = {
    "n_calls": int(n),
    "noise_orig_n": int((r.topic_id_orig == -1).sum()), "noise_orig_pct": round(100 * float((r.topic_id_orig == -1).mean()), 1),
    "noise_remaining_n": int((~assigned).sum()), "noise_remaining_pct": round(100 * float((~assigned).mean()), 1),
    "reassigned_n": int((r.reassign_source == "consensus_emb_ctf").sum()),
    "area_share_among_assigned_pct": {k: round(100 * v / max(1, int(assigned.sum())), 1) for k, v in r.loc[assigned, "area"].value_counts().items()},
    "code_counts": {k: int(v) for k, v in dist.items()},
    "topics_used": int(r.loc[assigned, "topic_id_reassigned"].nunique()),
    "cos_max_all_pctiles": {p: round(float(np.percentile(r.cos_max_all, p)), 3) for p in (5, 25, 50, 75, 95)},
    "docs_with_zero_tokens_kept": int((r.n_tokens_kept == 0).sum()),
    "tokens_kept_median": float(np.median(r.n_tokens_kept)),
    "training_reference": {"cos_note": "학습 통화 17,642의 비교값은 기준 parquet 참고"},
}


def wilson(k, n_):
    lo, hi = pc.wilson(k, n_)
    return {"k": int(k), "n": int(n_), "pct": round(100 * k / n_, 1) if n_ else None, "wilson_lo": lo, "wilson_hi": hi}


def verdict(k, n_):
    if n_ == 0:
        return "산출 불가"
    p = 100 * k / n_
    lo = pc.wilson(k, n_)[0]
    if p >= 75 and lo >= 70:
        return "사용 가능"
    if p >= 70 or p >= 75:
        return "조건부"
    return "미달"


res = {"shift": shift}
# 5) 정답이 있으면 비교(가상데이터 규격)
if a.labels:
    L = pd.read_csv(a.labels, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    L = L.rename(columns={a.label_id_col: "통화ID", a.label_code_col: "exp", a.label_secondary_col: "sec", a.label_group_col: "grp", a.label_status_col: "status"})
    bad = sorted(set(L.exp) - set(codes))
    if bad:
        print("중단: 코드북 v5에 없는 정답 코드:", bad)
        sys.exit(1)
    J = r.merge(L[["통화ID", "exp", "sec", "grp", "status"]], on="통화ID", how="left")
    assert J.exp.notna().all() and len(J) == n
    J["assigned"] = J.code_v5 != ""
    J["match_main"] = J.assigned & (J.code_v5 == J.exp)
    J["match_main_or_sec"] = J.match_main | (J.assigned & (J.sec != "") & (J.code_v5 == J.sec))
    J["match_area"] = J.assigned & (J.area == J.exp.map(pc.area))
    cmp_ = {}
    for grp in sorted(J.grp.unique()):
        s = J[J.grp == grp]
        row = {"status": sorted(s.status.unique()), "n": int(len(s)), "assigned_n": int(s.assigned.sum()), "unassigned_n": int((~s.assigned).sum())}
        if grp in ("A", "B", "C"):
            na = int(s.assigned.sum())
            row["match_main_of_assigned"] = wilson(int(s.match_main.sum()), na)
            row["match_main_of_all_noise_as_wrong"] = wilson(int(s.match_main.sum()), len(s))
            row["match_area_of_assigned"] = wilson(int(s.match_area.sum()), na)
            row["verdict_main_of_assigned"] = verdict(int(s.match_main.sum()), na)
            if grp == "C":
                row["match_main_or_secondary_of_assigned"] = wilson(int(s.match_main_or_sec.sum()), na)
        else:  # D: 코드로 배정되면 오배정 신호
            row["unassigned_pct_good"] = wilson(int((~s.assigned).sum()), len(s))
            row["assigned_to_code_n"] = int(s.assigned.sum())
            row["assigned_area_counts"] = {k: int(v) for k, v in s.loc[s.assigned, "area"].value_counts().items()}
        cmp_[grp] = row
    main = J[J.grp.isin(["A", "B", "C"])]
    na = int(main.assigned.sum())
    cmp_["ABC_overall"] = {"n": int(len(main)), "assigned_n": na, "match_main_of_assigned": wilson(int(main.match_main.sum()), na),
                           "match_main_of_all_noise_as_wrong": wilson(int(main.match_main.sum()), len(main)),
                           "verdict_main_of_assigned": verdict(int(main.match_main.sum()), na)}
    # 코드별(정답 기준, 참고)
    pc_ = []
    for cde, s in main.groupby("exp"):
        pc_.append({"expected": cde, "n": int(len(s)), "assigned": int(s.assigned.sum()), "match": int(s.match_main.sum())})
    res["compare"] = cmp_
    J[["통화ID", "grp", "status", "exp", "sec", "code_v5_orig", "code_v5", "topic_id_orig", "topic_id_reassigned", "reassign_source", "cos_max_all", "n_tokens_kept", "match_main", "match_main_or_sec"]].to_csv(
        OUT / "compare_rows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pc_).to_csv(OUT / "compare_by_expected_code.csv", index=False, encoding="utf-8-sig")
lap("done")

r.drop(columns=[]).to_parquet(OUT / "assigned.parquet")
res["meta"] = {"name": a.name, "device": dev, "dtype": str(dtype).split(".")[-1], "batch_size": a.batch_size, "model_dir_rel": tr["model_dir"], "threshold": pc.FROZEN["noise_reassign"]["threshold"],
               "seconds_by_step": T, "seconds_total": round(time.time() - t0, 1), "rss_gb": pc.peak_mem_gb(),
               "note": "재학습 없음, 동결 항목 변경 없음, C32 규칙은 발화 구조가 없어 미적용, 검증 전 사전 버전"}
pc.write_status(STEP, {"stage": "assign_compare", "ok": True, **res})
(OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
