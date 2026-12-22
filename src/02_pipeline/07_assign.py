"""07 단계 4·3b: 노이즈 재배정(합의 규칙, 코사인 임계값은 동결 0.70)과 저장 모델 배정 점검. 사전 버전, 검증 전.
- reassign: 03_bertopic_train의 학습 배정(topic_id)에서 노이즈 통화를 재배정함(기존 04_noise_reassign_sim.py의 합의 규칙: 임베딩 상위 토픽 = c-TF-IDF 상위 토픽 이고 코사인 >= 0.70).
  기존 llm_bertopic_kure_full_reassigned.parquet와 열 단위로 대조해 일치율을 상태에 기록함.
- saved: 저장된 모델(학습 다시 안 함)로 기존 17,642통화를 새로 배정하는 함수(pipeline_common.assign_new_calls)를 시험하고 기존 배정과 일치율을 보고함(UMAP.transform 특성상 100%가 아님).
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["reassign", "saved"])
ap.add_argument("--cache-dir", default=str(pc.P.work("cache")))
ap.add_argument("--kiwi-workers", type=int, default=8)
a = ap.parse_args()
t0 = time.time()
ids, docs, _ = pc.load_calls()
emb = np.load(pc.ROOT / pc.read_status("02_embed")["emb_path"])
tr = pc.read_status("03_bertopic_train")
mdir = pc.ROOT / tr["model_dir"]
base = pd.read_parquet(pc.P.processed / "llm_bertopic_kure_full_reassigned.parquet")
assert (base.통화ID.values == ids).all()
t2c, codes = pc.v5_topic_codes()
codeof = lambda t: np.array([t2c.get(int(x), "") if x >= 0 else "" for x in t], object)
toks_raw, tok_cached = pc.cached_tokens(docs, a.cache_dir, a.kiwi_workers)
step = "04_reassign" if a.what == "reassign" else "03b_assign_check"
if a.what == "reassign":
    bt, centers, vocab = pc.load_model(mdir)
    toks, _ = pc.filter_tokens(toks_raw, keep_vocab=vocab)
    topics = pd.read_parquet(pc.RUN / "03_bertopic_train" / "topics_train.parquet").topic_id.values
    r = pc.reassign_noise(bt, toks, emb, topics, centers, pc.FROZEN["noise_reassign"]["threshold"])
else:
    r = pc.assign_new_calls(mdir, emb, toks_raw)
r.insert(0, "통화ID", ids)
r["code_v5_reassigned"] = codeof(r.topic_id_reassigned.values)
r["code_v5_orig"] = codeof(r.topic_id_orig.values)
r.to_parquet(pc.step_dir(step) / ("reassigned.parquet" if a.what == "reassign" else "assigned_saved_model.parquet"))
bc = codeof(base.topic_id_reassigned.values)
bo = codeof(base.topic_id_orig.values)
st = {"n_calls": int(len(r)), "noise_orig": int((r.topic_id_orig == -1).sum()), "noise_reassigned_remaining": int((r.topic_id_reassigned == -1).sum()),
      "noise_reassigned_remaining_baseline": int((base.topic_id_reassigned == -1).sum()),
      "topic_orig_match_pct": round(100 * float((r.topic_id_orig.values == base.topic_id_orig.values).mean()), 3),
      "topic_reassigned_match_pct": round(100 * float((r.topic_id_reassigned.values == base.topic_id_reassigned.values).mean()), 3),
      "code_v5_reassigned_match_pct": round(100 * float((r.code_v5_reassigned.values == bc).mean()), 3),
      "code_v5_orig_match_pct": round(100 * float((r.code_v5_orig.values == bo).mean()), 3),
      "n_reassigned": int((r.reassign_source == "consensus_emb_ctf").sum()), "n_reassigned_baseline": int((base.reassign_source.str.startswith("consensus")).sum()),
      "token_cache_used": tok_cached, "seconds": round(time.time() - t0, 1), "rss_gb": pc.peak_mem_gb()}
pc.write_status(step, st)
print(st)
