"""07 단계 3: BERTopic 학습(동결 파라미터)과 모델 저장. 사전 버전, 검증 전.
- 입력: 임베딩(02_embed 상태의 emb_path), 토큰(Kiwi, 캐시 가능), 동결 파라미터(pipeline.yaml frozen.params: UMAP 15/5/0/cosine, HDBSCAN 100/20/eom, seed 42, 불용어 106개, c-TF-IDF).
- 기존 04 코드(04_bertopic_pilot.py)는 UMAP 좌표를 캐시로 넣는 방식이라 모델 객체가 없었음. 여기서는 UMAP·HDBSCAN(prediction_data=True) 객체를 BERTopic에 넣어 학습하고 저장함.
  기존 캐시 좌표(04_umap_kure_full_nn15_s42.npy)와 새로 계산한 좌표를 대조해 상태에 기록함(코드 로직 변경 없음, 비교용).
- 저장: <run>/03_bertopic_train/model/ (BERTopic pickle: UMAP·HDBSCAN·c-TF-IDF 포함, 직접 만든 파일만 불러올 것) + bundle.json(토픽 중심은 centers.npy, 어문 어휘 keep_vocab).
- 산출: topics_train.parquet(통화ID, topic_id), status.json(기존 배정 일치율 등). 통화 원문은 저장하지 않음.
- PC마다 조정 가능: --threads --cache-dir(토큰 캐시) --kiwi-workers. 동결: 파라미터 전부.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", default=str(pc.P.work("cache")))
ap.add_argument("--kiwi-workers", type=int, default=8)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--model-dir", default=None)
a = ap.parse_args()
if a.threads:
    import os
    os.environ["NUMBA_NUM_THREADS"] = str(a.threads)
t0 = time.time()
import umap, hdbscan
from bertopic import BERTopic
from sklearn.metrics import adjusted_rand_score

U, H = pc.FROZEN["umap"], pc.FROZEN["hdbscan"]
SEED = pc.FROZEN["seed"]
emb = np.load(pc.ROOT / pc.read_status("02_embed")["emb_path"])
ids, docs, _ = pc.load_calls()
assert len(ids) == len(emb)
toks_raw, tok_cached = pc.cached_tokens(docs, a.cache_dir, a.kiwi_workers)
toks, vocab = pc.filter_tokens(toks_raw)
pc.log("03_bertopic_train", f"토큰 준비(캐시 {tok_cached}), 어휘 {len(vocab)}, 경과 {time.time() - t0:.0f}s")
um = umap.UMAP(n_neighbors=U["n_neighbors"], n_components=U["n_components"], min_dist=U["min_dist"], metric=U["metric"], random_state=SEED)
hd = hdbscan.HDBSCAN(min_cluster_size=H["min_cluster_size"], min_samples=H["min_samples"], metric=H["metric"], cluster_selection_method=H["selection"], prediction_data=True)
bt = BERTopic(embedding_model=None, umap_model=um, hdbscan_model=hd, vectorizer_model=pc.count_vectorizer(), calculate_probabilities=False, verbose=False, language="korean")
t1 = time.time()
tp, _ = bt.fit_transform(toks, embeddings=emb)
tp = np.array(tp)
fit_sec = round(time.time() - t1, 1)
pc.log("03_bertopic_train", f"학습 완료 {fit_sec}s, 토픽 {len(set(tp) - {-1})}, 노이즈 {int((tp == -1).sum())}")
out = pc.step_dir("03_bertopic_train")
mdir = Path(a.model_dir) if a.model_dir else out / "model"
mdir.mkdir(parents=True, exist_ok=True)
bt.save(str(mdir / "model.pkl"), serialization="pickle")
centers = pc.topic_centers(emb, tp)
np.save(mdir / "centers.npy", centers)
(mdir / "bundle.json").write_text(json.dumps({"keep_vocab": vocab, "frozen_params_sha256": pc.params_sha(), "n_train": int(len(tp)), "seed": SEED,
                                              "versions": {k: v for k, v in pc.sysinfo().items() if k in ("bertopic", "umap-learn", "hdbscan", "scikit-learn", "kiwipiepy", "numpy")}}, ensure_ascii=False), encoding="utf-8")
pd.DataFrame({"통화ID": ids, "topic_id": tp}).to_parquet(out / "topics_train.parquet")
# 기존 산출물과 대조
base = pd.read_parquet(pc.P.processed / "llm_bertopic_kure_full.parquet")
assert (base.통화ID.values == ids).all()
bt0 = base.topic_id.values
st = {"n_calls": int(len(tp)), "n_topics": int(len(set(tp) - {-1})), "noise": int((tp == -1).sum()), "noise_baseline": int((bt0 == -1).sum()),
      "topic_exact_match_pct": round(100 * float((tp == bt0).mean()), 3), "noise_flag_match_pct": round(100 * float(((tp == -1) == (bt0 == -1)).mean()), 3),
      "ari_both_assigned": round(float(adjusted_rand_score(tp[(tp >= 0) & (bt0 >= 0)], bt0[(tp >= 0) & (bt0 >= 0)])), 4), "ari_all": round(float(adjusted_rand_score(tp, bt0)), 4),
      "token_cache_used": tok_cached, "fit_seconds": fit_sec, "model_dir": str(mdir.resolve().relative_to(pc.ROOT.resolve())).replace("\\", "/"),
      "model_mb": round(sum(f.stat().st_size for f in mdir.rglob("*") if f.is_file()) / 2**20, 1), "seconds": round(time.time() - t0, 1), "rss_gb": pc.peak_mem_gb()}
cu = Path(a.cache_dir) / "04_umap_kure_full_nn15_s42.npy"
if cu.exists():
    X = np.asarray(bt.umap_model.embedding_)
    st["umap_coord_max_abs_diff_vs_cache"] = float(np.abs(X - np.load(cu)).max())
pc.write_status("03_bertopic_train", st)
print(json.dumps(st, ensure_ascii=False))
