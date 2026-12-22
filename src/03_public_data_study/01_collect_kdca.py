"""연구 1 - 1단계: 질병관리청 감염병포털 공개 통계(선정 질병).
- 인플루엔자: 표본감시 의사환자(ILI) 분율, 주별(절기 단위로 제공)
- 그 외: 전수감시 월별 신고 건수 (00단계에서 받은 전체 질병 월별 자료에서 선정 질병만 추출)
"""
import sys, json, time, pathlib, urllib.request, urllib.parse
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *
BASE_URL = 'https://dportal.kdca.go.kr'
HDR = {'User-Agent': 'Mozilla/5.0 (student research project; non-commercial)', 'X-Requested-With': 'XMLHttpRequest'}

def post(path, params, tries=4):
    data = urllib.parse.urlencode(params).encode()
    for k in range(tries):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(BASE_URL + path, data=data, headers=HDR), timeout=150).read().decode('utf-8'))
        except Exception as e:
            print('retry', path, k, str(e)[:80], file=sys.stderr); time.sleep(5 * (k + 1))
    raise RuntimeError(path)

def main():
    d = post('/pot/is/st/influListAjax.do', {'icdNm': 'influ', 'startYear': '2023', 'endYear': '2027', 'yearGap': '4', 'age': '', 'sido': '', 'disIndex': '0'})
    (RAW / 'kdca_influenza_ili_weekly.json').write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
    allm = pd.read_csv(RAW / 'kdca_monthly_all_diseases_2016_2026.csv', index_col=0)
    codes = {k: v['kdca'] for k, v in DIS_CFG.items() if v['kdca'] != 'ILI'}
    sel = allm[list(codes.values())].rename(columns={v: k for k, v in codes.items()}).loc[PERIOD_START:PERIOD_END]
    sel.to_csv(RAW / 'kdca_monthly_selected.csv', encoding='utf-8-sig'); print('saved', sel.shape)

if __name__ == '__main__':
    main()
