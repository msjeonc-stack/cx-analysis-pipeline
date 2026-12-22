"""07 단계 6: C32 후보 표시(기존 규칙 그대로, 자동 재분류 없음). 사전 버전, 검증 전.
규칙 정의 구간(RULES~apply_rule)을 04_c32_candidate_rule.py 소스에서 그대로 읽어 실행함(구간 sha256을 동결값과 대조). 전체 통화에 주 규칙(last8)을 적용하고,
기존 150건 규칙 결과(04_c32_rule_eval150_flags.csv, sample_id 기준)와 겹치는 통화의 후보 표시 일치를 확인함.
"""
import hashlib, sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import pipeline_common as pc
t0 = time.time()
import re, math
src = (pc.HERE / "04_c32_candidate_rule.py").read_text(encoding="utf-8")
seg = src[src.index("# ---------------- 규칙 정의"):src.index("def wilson")]
seg_sha = hashlib.sha256(seg.encode("utf-8")).hexdigest()
assert seg_sha == pc.CFG["frozen"]["c32_segment_sha256"], "C32 규칙 구간이 동결값과 다름"
exec(compile(seg, "c32_rule_definition", "exec"))
d = pd.read_csv(pc.clean_csv_path(), encoding="utf-8-sig", usecols=["통화ID", "문장번호", "화자", "text"]).sort_values(["통화ID", "문장번호"])
rows = []
for cid, g in d.groupby("통화ID"):
    hit, n, h1, h2 = apply_rule(g[["화자", "text"]], BOTTOMS[MAIN])
    rows.append((cid, n >= MIN_GROUPS, n))
F = pd.DataFrame(rows, columns=["통화ID", "candidate", "n_groups"])
F.to_parquet(pc.step_dir("06_c32_flag") / "c32_flags_all.parquet")
# 기존 150건 결과와 대조
fl = pd.read_csv(pc.T4 / "04_c32_rule_eval150_flags.csv", encoding="utf-8-sig")
fin = pd.read_csv(pc.T4 / "04_eval150_relabeled_final_labels.csv", encoding="utf-8-sig")[["sample_id", "통화ID"]]
m = fl.merge(fin, on="sample_id").merge(F, on="통화ID", suffixes=("_old", "_new"))
agree = int((m.candidate_old.astype(bool) == m.candidate_new.astype(bool)).sum())
pc.write_status("06_c32_flag", {"rule_segment_sha_ok": True, "n_calls": int(len(F)), "n_candidates": int(F.candidate.sum()), "candidate_pct": round(100 * float(F.candidate.mean()), 2),
                                "eval150_overlap": int(len(m)), "eval150_candidate_agree": agree, "seconds": round(time.time() - t0, 1)})
print(len(F), int(F.candidate.sum()), agree, len(m))
