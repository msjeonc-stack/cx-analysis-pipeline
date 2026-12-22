"""연구 1 - 3단계: 위키백과(ko) 문서 조회수(일별) - 보조 관심 지표."""
import sys, json, time, pathlib, urllib.request, urllib.parse
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *

rows = []
for key, cfg in DIS_CFG.items():
    u = ('https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ko.wikipedia/all-access/user/'
         + urllib.parse.quote(cfg['wiki'].replace(' ', '_'), safe='') + '/daily/20240101/20261031')
    for k in range(5):
        try:
            j = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'student-research/1.0'}), timeout=60).read())
            for it in j['items']:
                rows.append({'disease': key, 'article': cfg['wiki'], 'date': it['timestamp'][:8], 'views': it['views']})
            break
        except Exception as e:
            print('retry', key, k, str(e)[:50]); time.sleep(5 * (k + 1))
    time.sleep(4)
df = pd.DataFrame(rows); df['date'] = pd.to_datetime(df['date'])
df.to_csv(RAW / 'wikipedia_pageviews_daily.csv', index=False, encoding='utf-8-sig'); print(df.groupby('disease').size())
