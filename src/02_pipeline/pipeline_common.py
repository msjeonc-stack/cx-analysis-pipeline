"""07 파이프라인 v0 공용 함수(사전 버전, 검증 전). 단계 스크립트 07_*.py가 불러 씀.
- 분석 정의(불용어, 토큰화 태그, UMAP·HDBSCAN 값, 임계값)는 pipeline.yaml의 frozen 블록과 기존 04 스크립트 구간에서 읽음. 여기에 값을 새로 정하지 않음.
- 통화 원문은 파일·로그에 남기지 않음(메모리에서만 사용). 출력은 집계·해시·ID 없는 지표만.
"""
import hashlib, importlib.metadata as im, json, math, os, platform, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / ".venv").exists())
sys.path.insert(0, str(ROOT / "tools"))
import paths  # noqa: E402

PROJECT = HERE.parent.name
P = paths.get(PROJECT)
PROJ = P.raw.parent.parent  # 프로젝트 폴더(동결 파일 경로의 기준)
T4 = P.stage("04") / "tables"
RUN = P.work("tmp") / "_pipeline_run"
LOGS = P.work("logs")
CFG = yaml.safe_load((HERE / "pipeline.yaml").read_text(encoding="utf-8"))
FROZEN = CFG["frozen"]["params"]
IDENT = CFG["identity"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def params_sha():
    return hashlib.sha256(json.dumps(CFG["frozen"]["params"], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def step_dir(step):
    d = RUN / step
    d.mkdir(parents=True, exist_ok=True)
    return d


def log(step, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {step}: {msg}"
    print(line, flush=True)


def write_status(step, d):
    d = {"step": step, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **d}
    (step_dir(step) / "status.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return d


def read_status(step):
    f = RUN / step / "status.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def peak_mem_gb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**30, 2)
    except Exception:
        return None


def sysinfo():
    d = {"os": platform.platform(), "python": platform.python_version(), "cpu_logical": os.cpu_count()}
    try:
        import psutil
        d["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    try:
        import torch
        d["torch"] = torch.__version__
        d["cuda"] = bool(torch.cuda.is_available())
        if d["cuda"]:
            d["gpu"] = torch.cuda.get_device_name(0)
            d["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:
        pass
    for p in ("bertopic", "umap-learn", "hdbscan", "scikit-learn", "sentence-transformers", "kiwipiepy", "numpy", "pandas"):
        try:
            d[p] = im.version(p)
        except Exception:
            pass
    return d


def clean_csv_path():
    """정제본 CSV 경로: 전처리 단계가 실행·검사 통과했으면 그 결과, 아니면 팀원 정제본(raw)."""
    st = read_status("00_preprocess")
    if st and st.get("mode") == "ran" and st.get("check_ok") and st.get("clean_csv"):
        return ROOT / st["clean_csv"]
    return next(P.raw.glob(CFG["inputs"]["clean_csv_glob"]))


def load_calls(csv=None):
    """통화 단위 문서(발화를 공백으로 이어 붙임). 기존 04_bertopic_pilot.py load_calls와 같은 방식."""
    csv = csv or clean_csv_path()
    d = pd.read_csv(csv, encoding="utf-8-sig", usecols=["통화ID", "문장번호", "text"]).sort_values(["통화ID", "문장번호"])
    d["text"] = d["text"].fillna("").astype(str)
    g = d.groupby("통화ID")["text"]
    ids = g.size().index.values
    docs = g.apply(lambda s: " ".join(s)).tolist()
    return ids, docs, d


def docs_sha(docs):
    h = hashlib.sha256()
    for x in docs:
        h.update(hashlib.sha256(x.encode("utf-8")).digest())
    return h.hexdigest()


# ---------- 토큰화(기존 04_bertopic_pilot.py의 STOP·태그 규칙을 소스에서 그대로 읽음) ----------
def _pilot_segment():
    src = (HERE / "04_bertopic_pilot.py").read_text(encoding="utf-8")
    seg = src[src.index("STOP = set("):src.index("def kiwi_tokens")]
    return seg, hashlib.sha256(seg.encode("utf-8")).hexdigest()


def stop_pilot():
    ns = {}
    exec(compile(_pilot_segment()[0], "pilot_stop", "exec"), ns)
    return ns["STOP"]


def stop_applied():
    f = T4 / "04_stopwords_applied.csv"
    return set(pd.read_csv(f, encoding="utf-8-sig").word)


def kiwi_tokens(docs, workers=8):
    from kiwipiepy import Kiwi
    STOP = stop_pilot()
    kiwi = Kiwi(num_workers=workers)
    clean = [re.sub(r"\[[^\]]*\]", " ", x) for x in docs]
    out = []
    for r in kiwi.tokenize(clean):
        toks = []
        for t in r:
            if t.tag in ("NNG", "NNP", "XR"):
                w = t.form
            elif t.tag in ("VV", "VA"):
                w = t.form + "다"
            else:
                continue
            if len(w) >= 2 and w not in STOP:
                toks.append(w)
        out.append(" ".join(toks))
    return out


def filter_tokens(toks, keep_vocab=None):
    """문서빈도>=5 단어만 유지하고 적용 불용어 제거. keep_vocab이 있으면(저장 모델) 학습 때 어휘만 유지."""
    from collections import Counter
    if keep_vocab is None:
        dfc = Counter(w for t in toks for w in set(t.split()))
        stop = stop_applied()
        keep_vocab = {w for w, c in dfc.items() if c >= FROZEN["tokens"]["min_doc_freq"] and w not in stop}
    else:
        keep_vocab = set(keep_vocab)
    return [" ".join(w for w in t.split() if w in keep_vocab) for t in toks], sorted(keep_vocab)


def count_vectorizer():
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=1, max_df=1.0, ngram_range=(1, 1))


def cached_tokens(docs, cache_dir, workers):
    """토큰 캐시(문서 해시가 같을 때만 재사용). 캐시를 쓰면 상태에 표시."""
    key = docs_sha(docs)
    f = Path(cache_dir) / "07_tokens.parquet"
    m = Path(cache_dir) / "07_tokens_meta.json"
    if f.exists() and m.exists() and json.loads(m.read_text())["docs_sha"] == key:
        return pd.read_parquet(f)["tok"].tolist(), True
    toks = kiwi_tokens(docs, workers)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tok": toks}).to_parquet(f)
    m.write_text(json.dumps({"docs_sha": key}))
    return toks, False


# ---------- 노이즈 재배정(기존 04_noise_reassign_sim.py의 합의 규칙) ----------
def reassign_noise(bt, toks_filtered, emb, topics, centers, th):
    """노이즈(-1) 통화: 임베딩-토픽 중심 코사인 상위 토픽 == c-TF-IDF 상위 토픽 이고 코사인 >= th 이면 그 토픽으로 재배정."""
    from sklearn.metrics.pairwise import cosine_similarity
    topics = np.asarray(topics)
    nz = np.where(topics == -1)[0]
    out = pd.DataFrame({"topic_id_orig": topics, "topic_id_reassigned": topics, "reassign_source": "original"})
    for c in ("emb_cos_top1", "emb_gap_top1_top2", "ctf_cos_top1", "emb_top_topic", "ctf_top_topic"):
        out[c] = np.nan
    if len(nz) == 0:
        return out
    cos = emb[nz] @ centers.T
    srt = np.sort(cos, 1)
    emb_top = cos.argmax(1)
    Xc = bt.vectorizer_model.transform([toks_filtered[i] for i in nz])
    Dv = bt.ctfidf_model.transform(Xc)
    ct = cosine_similarity(Dv, bt.c_tf_idf_[1:])
    ctf_top = ct.argmax(1)
    ok = (emb_top == ctf_top) & (srt[:, -1] >= th - 1e-12)
    out.loc[nz, "emb_cos_top1"] = srt[:, -1]
    out.loc[nz, "emb_gap_top1_top2"] = srt[:, -1] - srt[:, -2]
    out.loc[nz, "ctf_cos_top1"] = ct.max(1)
    out.loc[nz, "emb_top_topic"] = emb_top
    out.loc[nz, "ctf_top_topic"] = ctf_top
    out.loc[nz, "reassign_source"] = np.where(ok, "consensus_emb_ctf", "remaining_noise")
    out.loc[nz[ok], "topic_id_reassigned"] = emb_top[ok]
    return out


def topic_centers(emb, topics):
    tids = sorted(set(topics) - {-1})
    C = np.stack([emb[topics == k].mean(0) for k in tids])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def v5_topic_codes():
    """동결 코드북 v5 xlsx에서 토픽->코드(topic_id, v5_code 열이 있는 시트)와 코드 목록."""
    xl = pd.ExcelFile(P.stage("04") / "tables" / CFG["frozen"]["codebook"])
    t2c, codes = None, None
    for s in xl.sheet_names:
        d = pd.read_excel(xl, sheet_name=s, dtype=str)
        if {"topic_id", "v5_code"} <= set(d.columns):
            t2c = {int(str(a).lstrip("Tt")): b for a, b in zip(d.topic_id, d.v5_code)}
        if {"code_id", "code_name"} <= set(d.columns):
            codes = d[~d.code_name.str.startswith("(폐기)")].code_id.tolist()
    assert t2c is not None and codes is not None and len(codes) == FROZEN["n_codes"], "코드북 v5 구조 확인 실패"
    return t2c, codes


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0, c - h), 1), round(100 * min(1, c + h), 1))


def area(c):
    if c in ("C98", "C99"):
        return "Z"
    return "A" if int(str(c)[1:]) <= 13 else "B"


# ---------- 저장 모델로 새 통화 배정(이번에 처음 만든 함수) ----------
def load_model(model_dir):
    """저장된 BERTopic 모델(pickle, 이 파이프라인이 만든 파일만), 토픽 중심, 어휘 목록."""
    from bertopic import BERTopic
    mdir = Path(model_dir)
    bt = BERTopic.load(str(mdir / "model.pkl")) if (mdir / "model.pkl").exists() else BERTopic.load(str(mdir))
    return bt, np.load(mdir / "centers.npy"), json.loads((mdir / "bundle.json").read_text(encoding="utf-8"))["keep_vocab"]


def assign_new_calls(model_dir, emb, toks_raw, th=None):
    """저장 모델로 새 통화 배정(재학습 없음): UMAP.transform + HDBSCAN approximate_predict -> 노이즈 재배정 합의 규칙.
    emb: 정규화된 KURE-v1 전체 길이 임베딩, toks_raw: Kiwi 토큰(필터 전). 반환: reassign_noise와 같은 열의 DataFrame."""
    bt, centers, vocab = load_model(model_dir)
    toks, _ = filter_tokens(toks_raw, keep_vocab=vocab)
    topics, _ = bt.transform(toks, embeddings=emb)
    return reassign_noise(bt, toks, emb, np.asarray(topics), centers, th if th is not None else FROZEN["noise_reassign"]["threshold"])
