"""연구 1 - 0단계: 분석할 질병을 '정해 놓고' 시작하지 않고, 기준에 따라 후보를 훑어 고른다.
재설계보고서 v10의 질병 선정 기준: (1) 감시자료를 주·월 단위로 구할 수 있을 것 (2) 증상·예방·검사 같은 정보 목적을 검색어로 만들 수 있을 것
(3) 검색 관심이 너무 낮아 지수가 불안정하지 않을 것. 여기에 (4) 신고 규모와 변동이 있어 볼 만한 움직임이 있을 것을 더했다.
이 파일은 1단계: 감염병포털 전수감시 감염병 전체의 월별 신고 건수(2016~2026)를 받아 규모와 변동을 계산한다.
"""
import urllib.request, urllib.parse, json, re, time, sys, pathlib
import numpy as np, pandas as pd
BASE = 'https://dportal.kdca.go.kr'
RAW = pathlib.Path(__file__).resolve().parent.parent / 'data_raw'; PROC = pathlib.Path(__file__).resolve().parent.parent / 'data_processed'
HDR = {'User-Agent': 'Mozilla/5.0 (student research project; non-commercial)', 'X-Requested-With': 'XMLHttpRequest'}
START, END = 2016, 2026

def req(path, params=None, tries=4):
    data = urllib.parse.urlencode(params).encode() if params is not None else None
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(BASE + path, data=data, headers=HDR), timeout=150).read().decode('utf-8', 'replace')
        except Exception as e:
            print('retry', path, k, str(e)[:60], file=sys.stderr, flush=True); time.sleep(5 * (k + 1))
    raise RuntimeError(path)

def disease_list():
    t = req('/pot/is/inftnsdsEDW.do')
    m = re.search(r'id="dissYearMonthFrmIcdCd">(.*?)</select>', t, re.S)
    out = []
    for g, gc, body in re.findall(r'<optgroup label="([^"]+)"[^>]*data-icdgrpCd="(\d+)">(.*?)</optgroup>', m.group(1), re.S):
        for code, name in re.findall(r'<option value="([A-Z0-9]+)">([^<]+)', body):
            out.append({'grade': g, 'grp': gc, 'code': code, 'name': name.lstrip('@')})
    return pd.DataFrame(out)

def monthly(grp, code):
    t = req('/pot/is/selectBassDissStatsListEDWAjax.do', {'frmNm': 'dissYearMonthFrm', 'startDt': str(START), 'endDt': str(END), 'icdgrpCd': grp, 'icdCd': code})
    d = json.loads(t)['value']['data']; rows = {}
    for r in d:
        y = int(r['TITLE'])
        for m in range(1, 13):
            v = str(r.get(f'COLUMN{m + 1}', '')).replace(',', '').strip()
            if re.fullmatch(r'\d+(\.\d+)?', v): rows[pd.Period(f'{y}-{m:02d}', 'M')] = float(v)
    return pd.Series(rows, dtype=float)

if __name__ == '__main__':
    dl = disease_list(); print(len(dl), 'diseases', flush=True)
    dl.to_csv(RAW / 'kdca_disease_list.csv', index=False, encoding='utf-8-sig')
    series = {}
    for _, r in dl.iterrows():
        try: series[r['code']] = monthly(r['grp'], r['code'])
        except Exception as e: print('fail', r['name'], e, flush=True); continue
        time.sleep(0.5)
    df = pd.DataFrame(series).sort_index(); df.to_csv(RAW / 'kdca_monthly_all_diseases_2016_2026.csv', encoding='utf-8-sig')
    print(df.shape)
