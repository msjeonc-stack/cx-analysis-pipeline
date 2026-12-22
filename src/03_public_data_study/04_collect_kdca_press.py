"""연구 1 - 4단계: 질병관리청 보도자료 제목·게시일(선정 질병 키워드 검색). 본문은 수집하지 않는다.
사이트의 날짜 입력은 오작동하므로 쓰지 않고 전체를 받아 분석 기간만 남긴다."""
import sys, re, time, html, pathlib, urllib.request, urllib.parse
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *
HDR = {'User-Agent': 'Mozilla/5.0 (student research project; non-commercial)'}

def post(page, word):
    d = urllib.parse.urlencode({'findType': 'sj', 'findWord': word, 'page': page, 'findClSeq': '', 'findOpnwrd': ''}).encode()
    for k in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request('https://www.kdca.go.kr/bbs/kdca/41/artclList.do', data=d, headers=HDR), timeout=60).read().decode('utf-8', 'replace')
        except Exception as e:
            print('retry', word, page, k, str(e)[:50]); time.sleep(4 * (k + 1))
    raise RuntimeError('failed')

def parse(t):
    rows = []
    for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', t, re.S):
        tds = re.findall(r'<td[^>]*>(.*?)</td>', tr, re.S)
        if len(tds) < 4: continue
        cells = [re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', x))).strip() for x in tds]
        m = re.search(r'(\d{4}\.\d{2}\.\d{2})', ' '.join(cells))
        if m: rows.append({'no': cells[0], 'title': cells[1].replace('새글', '').strip(), 'dept': cells[2], 'date': m.group(1).replace('.', '-')})
    return rows

allrows = []
for dis, cfg in DIS_CFG.items():
    for w in cfg['press_keywords']:
        p = 1
        while p <= 60:
            rows = parse(post(p, w))
            if not rows: break
            for r in rows: r.update(disease=dis, keyword=w)
            allrows += rows
            if len(rows) < 10: break
            p += 1; time.sleep(1)
        print(dis, w, 'pages', p, flush=True)
df = pd.DataFrame(allrows).drop_duplicates(['disease', 'no'])
df = df[(df['date'] >= PERIOD_START + '-01') & (df['date'] <= '2026-11-07')]
df.to_csv(RAW / 'kdca_press_titles.csv', index=False, encoding='utf-8-sig'); print(df.groupby('disease').size())
