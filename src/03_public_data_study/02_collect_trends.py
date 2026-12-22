"""연구 1 - 2단계: Google Trends (한국, 주별, 분석 기간).
(a) 질병별 검색 지수: [기준어 '독감', 질병 검색어]를 한 요청에 넣어 질병 간 규모를 같은 척도로 비교한다.
(b) 관련 검색어(상위): 전체 기간과 '유행기'(신고 정점 월 앞뒤 2개월)를 나눠 받는다.
Google이 요청을 제한(429)하면 오래 기다렸다 다시 시도한다. 받은 파일은 건너뛰므로 중단 후 다시 실행해도 된다.
"""
import sys, time, json, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *
from pytrends.request import TrendReq
ANCHOR = '독감'

def fetch(fn, tries=8):
    for k in range(tries):
        try:
            pt = TrendReq(hl='ko-KR', tz=-540, timeout=(10, 40), retries=0, backoff_factor=0)
            return fn(pt)
        except Exception as e:
            wait = min(120 * (k + 1), 900)
            print('retry', k, str(e)[:50], 'wait', wait, file=sys.stderr, flush=True); time.sleep(wait)
    raise RuntimeError('trends failed')

def peak_window(key):
    if key == 'influenza':
        return '2024-11-01 2025-03-31'      # 2024-25절기 정점(2025년 1월) 앞뒤
    s = pd.read_csv(RAW / 'kdca_monthly_selected.csv', index_col=0)[key]
    m = pd.Period(s.idxmax(), 'M')
    return f"{(m - 2).start_time.date()} {(m + 2).end_time.date()}"

def main():
    for key, term in BASE.items():
        f = RAW / f'trends_{key}_weekly.csv'
        if f.exists(): continue
        terms = [term] if term == ANCHOR else [ANCHOR, term]
        def q(pt):
            pt.build_payload(terms, geo='KR', timeframe=TRENDS_FRAME)
            return pt.interest_over_time().drop(columns=['isPartial'], errors='ignore')
        df = fetch(q)
        df['rel_to_anchor_mean'] = df[term] / df[ANCHOR].mean() if term != ANCHOR else 1.0
        df.to_csv(f, encoding='utf-8-sig'); print('weekly', key, df.shape, flush=True); time.sleep(20)
    rq_file = RAW / 'trends_related_queries.csv'
    done = pd.read_csv(rq_file) if rq_file.exists() else pd.DataFrame(columns=['disease', 'window', 'type', 'query', 'value'])
    rows = done.to_dict('records')
    for key, term in BASE.items():
        for win, frame in (('all', TRENDS_FRAME), ('peak', peak_window(key))):
            if ((done['disease'] == key) & (done['window'] == win)).any(): continue
            def q(pt):
                pt.build_payload([term], geo='KR', timeframe=frame)
                return pt.related_queries()[term]
            rq = fetch(q)
            for typ in ('top', 'rising'):
                x = rq.get(typ)
                if x is not None:
                    for _, r in x.iterrows():
                        rows.append({'disease': key, 'window': win, 'type': typ, 'query': r['query'], 'value': r['value']})
            pd.DataFrame(rows).to_csv(rq_file, index=False, encoding='utf-8-sig'); print('related', key, win, flush=True); time.sleep(20)
    json.dump({k: peak_window(k) for k in BASE}, open(RAW / 'peak_windows.json', 'w', encoding='utf-8'), ensure_ascii=False)

if __name__ == '__main__':
    main()
