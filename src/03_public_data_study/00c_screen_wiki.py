"""연구 1 - 0c단계: 후보 질병의 위키백과(ko) 문서 조회수(2024-01~2026-10)로 시민 관심의 규모를 확인한다(Google Trends 보조 기준)."""
import urllib.request, urllib.parse, json, time, pathlib
import pandas as pd
RAW = pathlib.Path(__file__).resolve().parent.parent / 'data_raw'
ART = {'인플루엔자': '인플루엔자', '수두': '수두', '백일해': '백일해', '성홍열': '성홍열', '유행성이하선염': '볼거리', 'C형간염': 'C형_간염', '쯔쯔가무시증': '쯔쯔가무시병',
       '매독': '매독', 'A형간염': 'A형_간염', 'E형간염': 'E형_간염', '레지오넬라증': '레지오넬라증', '말라리아': '말라리아', '장출혈성대장균감염증': '장출혈성_대장균',
       '폐렴구균 감염증': '폐렴구균', 'CRE 감염증': '카바페넴내성장내세균목'}
rows = []
for k, a in ART.items():
    u = ('https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ko.wikipedia/all-access/user/' + urllib.parse.quote(a, safe='') + '/monthly/20240101/20261031')
    try:
        j = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'student-research/1.0'}), timeout=60).read())
        for it in j['items']: rows.append({'disease': k, 'month': it['timestamp'][:6], 'views': it['views']})
    except Exception as e: print('fail', k, a, str(e)[:60])
    time.sleep(4)
pd.DataFrame(rows).to_csv(RAW / 'wikipedia_screen_monthly_2024_2026.csv', index=False, encoding='utf-8-sig')
d = pd.DataFrame(rows).pivot(index='month', columns='disease', values='views')
print(d.describe().loc[['count', 'mean', 'max']].round(0).T.sort_values('mean', ascending=False))
