"""07 파이프라인 v0 점검 단계(사전 버전, 검증 전): freeze | preprocess | input
- freeze: 동결 파일 sha256·동결 파라미터 해시를 pipeline.yaml 기록과 대조하고 PC 사양을 기록함. 하나라도 다르면 중단(exit 1).
- preprocess: 원본 합본 CSV(raw_original)가 없으면 건너뛰고 정제본으로 시작(상태에 skipped 표시). 있으면 전처리 사본을 실행하고 결과를 기존 정제본과 대조함.
  --selftest: 기존 정제본이 기대값(통화 수·행 수·text 해시)과 같은지만 확인함(원본 없이 대조 코드 시험).
- input: 정제본 CSV sha256·행·통화 수 대조.
통화 원문·ID는 출력하지 않음.
"""
import argparse, hashlib, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import pipeline_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["freeze", "preprocess", "input"])
ap.add_argument("--selftest", action="store_true")
a = ap.parse_args()
t0 = time.time()


def text_hash(csv):
    d = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False, usecols=["통화ID", "문장번호", "text"])
    d["통화ID"] = d["통화ID"].astype(int)
    d["문장번호"] = d["문장번호"].astype(int)
    d = d.sort_values(["통화ID", "문장번호"])
    return dict(n_calls=int(d["통화ID"].nunique()), n_rows=int(len(d)), text_sha256=hashlib.sha256("\n".join(d["text"]).encode("utf-8")).hexdigest())


def do_freeze():
    bad = []
    rows = []
    for rel, h in pc.CFG["frozen"]["files"].items():
        f = pc.PROJ / rel
        got = pc.sha256(f) if f.exists() else "missing"
        rows.append({"file": rel, "ok": got == h})
        if got != h:
            bad.append(rel)
    ps_ok = pc.params_sha() == pc.CFG["frozen_params_sha256"]
    if not ps_ok:
        bad.append("frozen.params (동결 파라미터 블록이 바뀜)")
    seg_ok = pc._pilot_segment()[1] == pc.CFG["frozen"]["stop_segment_sha256"]
    if not seg_ok:
        bad.append("04_bertopic_pilot.py STOP 구간")
    pc.log("00_freeze_check", f"동결 파일 {len(rows)}개 중 불일치 {len(bad)}")
    pc.write_status("00_freeze_check", {"ok": not bad, "n_files": len(rows), "mismatch": bad, "params_sha_ok": ps_ok, "sysinfo": pc.sysinfo(), "seconds": round(time.time() - t0, 1)})
    if bad:
        print("동결 항목 불일치:", bad)
        sys.exit(1)


def expect():
    return pc.CFG["inputs"]


def do_input():
    csv = pc.clean_csv_path()
    th = text_hash(csv)
    e = expect()
    sha = pc.sha256(csv)
    ok = sha == e["clean_csv_sha256"] and th["n_calls"] == e["n_calls"] and th["n_rows"] == e["n_rows"] and th["text_sha256"] == e["text_sha256"]
    pc.log("01_input_check", f"통화 {th['n_calls']} 행 {th['n_rows']} 해시일치 {ok}")
    pc.write_status("01_input_check", {"ok": ok, "n_calls": th["n_calls"], "n_rows": th["n_rows"], "csv_sha_match": sha == e["clean_csv_sha256"], "text_sha_match": th["text_sha256"] == e["text_sha256"],
                                       "source": "preprocess_output" if "_pipeline_run" in str(csv) else "teammate_clean_csv", "seconds": round(time.time() - t0, 1)})
    if not ok:
        sys.exit(1)


def do_preprocess():
    e = expect()
    src = pc.P.raw.parent / e["original_dir"] / e["original_csv"]
    if a.selftest:
        th = text_hash(pc.clean_csv_path())
        ok = (th["n_calls"], th["n_rows"], th["text_sha256"]) == (e["n_calls"], e["n_rows"], e["text_sha256"])
        pc.log("00_preprocess", f"selftest 기대값 일치 {ok} {th['n_calls']} {th['n_rows']}")
        sys.exit(0 if ok else 1)
    if not src.exists():
        pc.log("00_preprocess", "원본 합본 CSV 없음: 건너뜀(팀원 정제본으로 시작)")
        pc.write_status("00_preprocess", {"mode": "skipped", "reason": "원본 합본 CSV(raw_original) 없음", "check_ok": None, "seconds": round(time.time() - t0, 1)})
        return
    out = pc.step_dir("00_preprocess") / "out"
    r = subprocess.run([sys.executable, "-I", str(pc.HERE / "01_preprocess_qa_first.py"), "--input", str(src), "--out-dir", str(out)], capture_output=True)
    if r.returncode != 0:
        pc.write_status("00_preprocess", {"mode": "failed", "check_ok": False})
        sys.exit(1)
    new_csv = out / "라벨링데이터_QA먼저_최종.csv"
    th = text_hash(new_csv)
    base = text_hash(next(pc.P.raw.glob(e["clean_csv_glob"])))
    ok = th == base and (th["n_calls"], th["n_rows"], th["text_sha256"]) == (e["n_calls"], e["n_rows"], e["text_sha256"])
    pc.log("00_preprocess", f"전처리 실행, 기존 정제본과 일치 {ok}")
    pc.write_status("00_preprocess", {"mode": "ran", "check_ok": ok, "n_calls": th["n_calls"], "n_rows": th["n_rows"], "clean_csv": str(new_csv.relative_to(pc.ROOT)).replace("\\", "/"),
                                      "seconds": round(time.time() - t0, 1)})
    if not ok:
        sys.exit(1)


{"freeze": do_freeze, "input": do_input, "preprocess": do_preprocess}[a.what]()
