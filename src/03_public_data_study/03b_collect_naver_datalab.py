"""연구 1 - 3b단계: 네이버 데이터랩 검색어트렌드(API).
사전 준비(사용자): https://developers.naver.com 에서 애플리케이션을 등록하고 '데이터랩(검색어트렌드)' 사용 설정 후
Client ID/Secret을 환경변수 NAVER_CLIENT_ID, NAVER_CLIENT_SECRET에 넣는다. (키는 코드나 파일에 적지 않는다)
주의: 재설계보고서 10쪽 - 결과를 별도로 저장·DB화·재사용하는 것을 금지하는 조항이 있다고 안내됨. 약관 확인 후 실행.
결과는 요청마다 0~100 상대값이다. 그룹마다 기준 그룹('독감')을 함께 넣어 척도를 맞춘다.
"""
import os, sys, json, time, pathlib, urllib.request
import pandas as pd
RAW = pathlib.Path(__file__).resolve().parent.parent / 'data_raw'
CID, CSEC = os.environ.get('NAVER_CLIENT_ID'), os.environ.get('NAVER_CLIENT_SECRET')
START, END = '2024-01-01', '2026-11-07'
def call(groups):
    body = json.dumps({'startDate': START, 'endDate': END, 'timeUnit': 'week', 'keywordGroups': groups}, ensure_ascii=False).encode()
    req = urllib.request.Request('https://openapi.naver.com/v1/datalab/search', data=body,
                                 headers={'X-Naver-Client-Id': CID, 'X-Naver-Client-Secret': CSEC, 'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=60).read().decode('utf-8'))
def main(diseases, anchor=('독감', ['독감', '인플루엔자'])):
    """diseases: {키: [검색어,...]} -> data_raw/naver_{키}_weekly.csv (기준 그룹 대비 비율로 보정)"""
    if not (CID and CSEC): sys.exit('NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 환경변수가 필요합니다.')
    for key, kws in diseases.items():
        r = call([{'groupName': anchor[0], 'keywords': anchor[1]}, {'groupName': key, 'keywords': kws}])
        cols = {}
        for res in r['results']: cols[res['title']] = pd.Series({p['period']: p['ratio'] for p in res['data']})
        df = pd.DataFrame(cols); df.index = pd.to_datetime(df.index)
        df.to_csv(RAW / f'naver_{key}_weekly.csv', encoding='utf-8-sig'); print(key, df.shape, flush=True); time.sleep(1)
if __name__ == '__main__':
    cfg = json.load(open(RAW.parent / 'code' / 'diseases_selected.json', encoding='utf-8'))
    main({k: v['naver_keywords'] for k, v in cfg.items()})
