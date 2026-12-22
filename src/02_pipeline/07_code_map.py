"""07 단계 5: 토픽 -> 코드 매핑(동결 코드북 v5 xlsx, C28 폐기·C20 흡수). 사전 버전, 검증 전.
04_reassign 결과의 재배정 토픽을 v5 토픽 매핑으로 코드화하고 코드별 통화 수를 기존 재배정 결과(v5 매핑 적용)와 대조함. 통화ID는 표에 쓰지 않음(parquet에는 키로만 둠).
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import pipeline_common as pc
t0 = time.time()
t2c, codes = pc.v5_topic_codes()
assert "C28" not in codes and "C20" in codes and "C28" not in set(t2c.values()), "C28이 남아 있음"
r = pd.read_parquet(pc.RUN / "04_reassign" / "reassigned.parquet")
r["major"] = r.code_v5_reassigned.map(lambda c: pc.area(c) if c else "미배정")
r.to_parquet(pc.step_dir("05_code_map") / "assign_codes.parquet")
base = pd.read_parquet(pc.P.processed / "llm_bertopic_kure_full_reassigned.parquet")
bc = base.topic_id_reassigned.map(lambda k: t2c.get(int(k), "") if k >= 0 else "")
cnt = pd.DataFrame({"new": r.code_v5_reassigned.replace("", "미배정").value_counts(), "baseline": bc.replace("", "미배정").value_counts()}).fillna(0).astype(int)
cnt["diff"] = cnt.new - cnt.baseline
cnt.index.name = "code"
cnt.to_csv(pc.step_dir("05_code_map") / "code_counts.csv", encoding="utf-8-sig")
pc.write_status("05_code_map", {"n_codes_codebook": len(codes), "n_codes_assigned": int((cnt.drop(index="미배정", errors="ignore").new > 0).sum()),
                                "code_counts_max_abs_diff": int(cnt["diff"].abs().max()), "unassigned": int(cnt.loc["미배정", "new"]) if "미배정" in cnt.index else 0,
                                "code_v5_match_pct_vs_baseline": round(100 * float((r.code_v5_reassigned.values == bc.values).mean()), 3), "seconds": round(time.time() - t0, 1)})
print(cnt.to_string())
