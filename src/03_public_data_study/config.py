"""연구 1 공통 설정: 질병 목록(00단계 선정 결과)과 분석 기간. 질병을 바꾸려면 여기와 diseases_selected.json만 고친다."""
import json, pathlib
CODE = pathlib.Path(__file__).resolve().parent
ROOT = CODE.parent
RAW, PROC, FIG = ROOT / 'data_raw', ROOT / 'data_processed', ROOT / 'figures'
PERIOD_START, PERIOD_END = '2024-01', '2026-10'          # 분석 기간(완결된 달). 최신 자료만 본다.
TRENDS_FRAME = '2024-01-01 2026-11-08'                    # Google Trends 요청 구간(주별)
DIS_CFG = json.load(open(CODE / 'diseases_selected.json', encoding='utf-8'))
DIS = {k: v['kr'] for k, v in DIS_CFG.items()}
BASE = {k: v['search_term'] for k, v in DIS_CFG.items()}
