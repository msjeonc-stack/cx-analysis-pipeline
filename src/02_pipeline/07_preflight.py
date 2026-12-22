"""07 사전 점검(PC 의존 설정 검사). run_pipeline.py가 --dry-run과 실행 시작 때 부름. 부족한 항목을 한국어로 알리고 '수정할 곳'을 표시함.
오류(필수 항목 부족)가 있으면 exit 1, 경고는 계속 진행 가능. 통화 원문·ID·절대경로·계정명은 출력하지 않음(경로는 프로젝트 기준 상대 표기).
"""
import importlib.metadata as im, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_common as pc

rows = []
def add(level, item, msg, where):
    rows.append((level, item, msg, where))
rel = lambda p: Path(p).resolve().relative_to(pc.ROOT.resolve()).as_posix() if str(Path(p).resolve()).startswith(str(pc.ROOT.resolve())) else "(작업 폴더 밖)"

# 1) 경로
clean = list(pc.P.raw.glob(pc.CFG["inputs"]["clean_csv_glob"]))
if not clean:
    add("오류", "정제본 CSV 경로", f"{rel(pc.P.raw)} 아래에 정제본 CSV가 없음", "00_data/raw/ (파일 위치) 또는 tools/paths.py(raw 경로 정의)")
else:
    ok = pc.sha256(clean[0]) == pc.CFG["inputs"]["clean_csv_sha256"]
    add("통과" if ok else "오류", "정제본 CSV 해시", "기록과 같음" if ok else "해시가 다름: 다른 파일이거나 수정됨(동결 입력)", "00_data/raw/ (파일을 다시 복사)")
for name, p in [("코드북 v5", pc.T4 / pc.CFG["frozen"]["codebook"]), ("합의 라벨(첫 250건)", pc.T4 / "04_eval_consensus_labels.csv"), ("재라벨링 라벨(150건)", pc.T4 / "04_eval150_relabeled_final_labels.csv"),
                ("기준 배정 parquet", pc.P.processed / "llm_bertopic_kure_full.parquet"), ("기준 재배정 parquet", pc.P.processed / "llm_bertopic_kure_full_reassigned.parquet")]:
    add("통과" if p.exists() else "오류", name, rel(p) + (" 있음" if p.exists() else " 없음"), "전달 폴더에 포함되어야 함(동결 입력)")
# 2) 캐시·모델
cf = pc.P.work("cache") / pc.CFG["frozen"]["params"]["embedding"]["cache_file"]
add("통과" if cf.exists() else "경고", "임베딩 캐시", "있음(표본 대조 후 재사용)" if cf.exists() else "없음: 전체 임베딩을 새로 계산(GPU 수 분, CPU 수십 분~수 시간)", "_work/cache/ (선택, 있으면 시간 절약)")
hf = Path.home() / ".cache" / "huggingface" / "hub" / "models--nlpai-lab--KURE-v1"
add("통과" if hf.exists() else "오류", "KURE-v1 모델 파일", "이 PC의 모델 캐시에 있음" if hf.exists() else "없음: 모델 다운로드는 사용자 승인 필요(승인 후 받거나 같은 팀 공유 경로의 파일 복사). 파이프라인은 오프라인(HF_HUB_OFFLINE=1)으로 읽음", "사용자 HF 캐시(HF_HOME 설정 가능)")
# 3) device
try:
    import torch
    cuda = torch.cuda.is_available()
    want = pc.CFG["vars"]["device"]
    if want == "cuda" and not cuda:
        add("오류", "device", "cuda를 지정했으나 이 PC에 GPU(CUDA)가 없음", "pipeline.yaml vars.device (auto 또는 cpu)")
    else:
        add("통과", "device", f"감지: {'GPU ' + torch.cuda.get_device_name(0) + ' (' + str(round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)) + 'GB)' if cuda else 'GPU 없음 -> CPU 사용(느림)'}, 설정 {want}", "pipeline.yaml vars.device / vars.batch_size")
        if cuda and pc.CFG["vars"]["batch_size"] > 8 and torch.cuda.get_device_properties(0).total_memory < 10 * 2**30:
            add("경고", "batch_size", "GPU 메모리 10GB 미만에서 배치 8 초과는 메모리 부족 위험", "pipeline.yaml vars.batch_size")
except Exception as e:
    add("오류", "torch", f"torch를 불러오지 못함: {type(e).__name__}", "requirements.txt로 .venv 다시 만들기(ONBOARDING_TEAMMATE.md 2절)")
# 4) 패키지 버전
for p_, want in pc.CFG["runtime"]["expected_versions"].items():
    try:
        got = im.version(p_)
        add("통과" if got.split("+")[0] == want.split("+")[0] else "경고", f"패키지 {p_}", f"설치 {got}, 기준 {want}" + ("" if got.split('+')[0] == want.split('+')[0] else " (다르면 UMAP 결과가 달라질 수 있음)"), "requirements.txt")
    except Exception:
        add("오류", f"패키지 {p_}", "설치되지 않음", "requirements.txt")
# 5) 디스크·메모리
free = shutil.disk_usage(pc.RUN.parent if pc.RUN.parent.exists() else pc.ROOT).free / 2**30
add("통과" if free >= pc.CFG["runtime"]["min_free_disk_gb"] else "오류", "디스크 여유", f"{free:.0f}GB (필요 {pc.CFG['runtime']['min_free_disk_gb']}GB 이상)", "pipeline.yaml runtime.min_free_disk_gb, 임시 폴더 위치는 tools/paths.py")
try:
    import psutil
    ram = psutil.virtual_memory().total / 2**30
    add("통과" if ram >= pc.CFG["runtime"]["min_ram_gb"] else "경고", "메모리", f"{ram:.0f}GB (권장 {pc.CFG['runtime']['min_ram_gb']}GB 이상)", "PC 사양(조정: vars.batch_size, vars.kiwi_workers 줄이기)")
except Exception:
    pass
# 6) 동결 해시
bad = [r for r, h in pc.CFG["frozen"]["files"].items() if not (pc.PROJ / r).exists() or pc.sha256(pc.PROJ / r) != h]
add("통과" if not bad else "오류", "동결 파일 해시", f"{len(pc.CFG['frozen']['files'])}개 모두 같음" if not bad else f"다른 파일 {len(bad)}개: {bad[:3]}", "동결 항목(수정 금지): 원본 전달본으로 다시 복사")
print("[사전 점검] 항목 / 판정 / 내용 / 수정할 곳")
for lv, it, msg, wh in rows:
    print(f"- [{lv}] {it}: {msg}  -> 수정할 곳: {wh}")
n_err = sum(1 for r in rows if r[0] == "오류")
print(f"[사전 점검 결과] 오류 {n_err}, 경고 {sum(1 for r in rows if r[0] == '경고')}")
sys.exit(1 if n_err else 0)
