"""07 단계 2: KURE-v1 전체 길이 임베딩(max_seq 2524). 사전 버전, 검증 전.
- 캐시(`04_emb_kure_full.npy`, 행 순서=통화ID 정렬)가 있으면 표본 N통화를 지금 PC에서 다시 계산해 코사인으로 대조하고, 기준 이상이면 재사용함(캐시 사용 표시).
  기준 미만이거나 캐시가 없으면 전체를 계산해 _pipeline_run에 저장함(기존 캐시는 덮어쓰지 않음). 전체 계산은 --chunk 단위로 체크포인트를 남기고 이어서 함.
- device auto: CUDA가 있으면 GPU(fp16, 원 실행과 같음), 없으면 CPU(fp32). CPU 전체 계산은 시간이 오래 걸릴 수 있음.
- PC마다 조정 가능: --device --batch-size --threads --cache-dir. 동결: 모델, max_seq_length, 표본 시드.
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--cache-dir", default=str(pc.P.work("cache")))
ap.add_argument("--check-n", type=int, default=64)
ap.add_argument("--chunk", type=int, default=500)
ap.add_argument("--force-full", action="store_true")
a = ap.parse_args()
F = pc.FROZEN["embedding"]
t0 = time.time()
import torch
from sentence_transformers import SentenceTransformer

if a.threads:
    torch.set_num_threads(a.threads)
dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
dtype = torch.float16 if dev == "cuda" else torch.float32
ids, docs, _ = pc.load_calls()
n = len(docs)
dsha = pc.docs_sha(docs)
cache = Path(a.cache_dir)
cf = cache / F["cache_file"]
pc.log("02_embed", f"통화 {n}, device={dev}, dtype={str(dtype).split('.')[-1]}, batch={a.batch_size}")
m = SentenceTransformer(F["model"], device=dev, model_kwargs={"torch_dtype": dtype})
m.max_seq_length = F["max_seq_length"]


def enc(texts):
    return m.encode(texts, batch_size=a.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


mode, emb_path, cos_stats = None, None, {}
if cf.exists() and not a.force_full:
    cached = np.load(cf)
    if cached.shape == (n, 1024):
        rs = np.random.RandomState(pc.FROZEN["seed"])
        idx = np.sort(rs.choice(n, a.check_n, replace=False))
        t1 = time.time()
        new = enc([docs[i] for i in idx])
        cs = (new * cached[idx]).sum(1)
        cos_stats = {"check_n": a.check_n, "cos_mean": float(cs.mean()), "cos_min": float(cs.min()), "check_seconds": round(time.time() - t1, 1),
                     "sec_per_call": round((time.time() - t1) / a.check_n, 3)}
        pc.log("02_embed", f"캐시 표본 대조 코사인 평균 {cs.mean():.5f} 최소 {cs.min():.5f}")
        if cs.min() >= pc.IDENT["emb_cos_min"]:
            mode, emb_path = "cache_reused", cf
if mode is None:
    mode = "computed"
    parts = pc.step_dir("02_embed") / "parts"
    parts.mkdir(exist_ok=True)
    outs = []
    for s in range(0, n, a.chunk):
        pf = parts / f"part_{s:06d}.npy"
        if pf.exists():
            outs.append(np.load(pf))
            continue
        e = enc(docs[s:s + a.chunk])
        np.save(pf, e)
        outs.append(e)
        pc.log("02_embed", f"{min(s + a.chunk, n)}/{n} 완료, 경과 {time.time() - t0:.0f}s")
    emb = np.concatenate(outs)
    emb_path = pc.step_dir("02_embed") / "emb_kure_full.npy"
    np.save(emb_path, emb)
    if cf.exists():
        c = np.load(cf)
        cs = (emb * c).sum(1)
        cos_stats.update({"full_cos_mean": float(cs.mean()), "full_cos_min": float(cs.min()), "full_cos_p01": float(np.percentile(cs, 1))})
pc.write_status("02_embed", {"mode": mode, "emb_path": str(Path(emb_path).resolve().relative_to(pc.ROOT.resolve())).replace("\\", "/"), "device": dev, "dtype": str(dtype).split(".")[-1],
                              "batch_size": a.batch_size, "n_calls": n, "docs_sha256": dsha, "cache_used": mode == "cache_reused", **cos_stats,
                              "seconds": round(time.time() - t0, 1), "rss_gb": pc.peak_mem_gb()})
