"""07 단계 8: 동일성 검사(기준 대비 일치율) 요약. 사전 버전, 검증 전. 기준값은 pipeline.yaml identity 블록. 하나라도 미달이면 exit 1.
PC를 조정했는데(조정 가능 변수가 기준 기본값과 다름) _work/logs/adjustment_log.md에 기록이 없으면 이것도 미달로 봄.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_common as pc
I = pc.IDENT
S = {k: pc.read_status(k) for k in ("02_embed", "03_bertopic_train", "03b_assign_check", "04_reassign", "05_code_map", "06_c32_flag", "07_eval_tables")}
rows = []
def chk(name, val, lim, kind):  # kind: min(값>=기준) | max(값<=기준)
    ok = (val is not None) and (val >= lim if kind == "min" else val <= lim)
    rows.append({"항목": name, "값": val, "기준": f"{'>=' if kind == 'min' else '<='} {lim}", "판정": "통과" if ok else "미달"})
e = S["02_embed"]
chk("임베딩 표본 코사인 최소(또는 전체 최소)", e.get("cos_min", e.get("full_cos_min")), I["emb_cos_min"], "min")
t = S["03_bertopic_train"]
chk("학습 토픽 배정 완전일치 %", t["topic_exact_match_pct"], I["train_topic_match_pct_min"], "min")
chk("학습 ARI(둘 다 배정된 통화)", t["ari_both_assigned"], I["train_ari_min"], "min")
r = S["04_reassign"]
chk("노이즈 재배정 후 토픽 일치 %", r["topic_reassigned_match_pct"], I["reassigned_topic_match_pct_min"], "min")
c = S["05_code_map"]
chk("코드(v5) 배정 일치 %(17,642통화)", c["code_v5_match_pct_vs_baseline"], I["code_match_pct_min"], "min")
chk("코드별 통화 수 최대 차이(건)", c["code_counts_max_abs_diff"], I["code_count_abs_diff_max"], "max")
s3 = S["03b_assign_check"]
chk("저장 모델 새 배정: 기존 코드와 일치 %", s3["code_v5_reassigned_match_pct"], I["saved_model_code_match_pct_min"], "min")
x = S["06_c32_flag"]
chk("C32 후보 표시 150건 일치(건)", x["eval150_candidate_agree"], x["eval150_overlap"] - I["c32_disagree_max"], "min")
v = S["07_eval_tables"]
chk("골드셋 대조표 불일치 행 수", v["n_mismatch"], I["eval_mismatch_rows_max"], "max")
# 조정 기록
d = CFG = pc.CFG
diff = {k: pc.CFG["vars"].get(k) for k in pc.CFG["tunable_defaults"] if pc.CFG["vars"].get(k) != pc.CFG["tunable_defaults"][k]}
log = pc.LOGS / "adjustment_log.md"
has_log = log.exists() and log.read_text(encoding="utf-8").strip() != ""
rows.append({"항목": "조정 변수 기록", "값": json.dumps(diff, ensure_ascii=False) if diff else "기본값 그대로", "기준": "조정했다면 _work/logs/adjustment_log.md 작성", "판정": "통과" if (not diff or has_log) else "미달"})
ok = all(r["판정"] == "통과" for r in rows)
pc.write_status("08_identity_check", {"ok": ok, "rows": rows})
for r_ in rows: print(r_)
if not ok: sys.exit(1)
