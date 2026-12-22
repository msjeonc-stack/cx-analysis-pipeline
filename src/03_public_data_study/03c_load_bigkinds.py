"""연구 1 - 3c단계: 빅카인즈(BigKinds) 뉴스 기사 수 집계.
사용자가 data_raw/빅카인즈/ 에 내려받은 엑셀(NewsResult_*.xlsx)을 읽는다.
파일 이름만 믿지 않고 내용(제목에 나온 질병명)으로 어느 질병의 검색 결과인지 확인한다. 같은 내용의 파일이 둘 이상이면 한 번만 센다.
기사 본문은 집계에 쓰지 않고 '일자'와 '뉴스 식별자'만 쓴다.
"""
import sys, glob, pathlib, json
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *
FOLDER = RAW / '빅카인즈'
BIRD = r'조류|가금|살처분|고병원성|동물인플루엔자|신종\s?인플루엔자|신종플루|H5N|철새'   # 'AI'는 인공지능 기사와 겹쳐 뺌
KW = {'influenza': '독감|인플루엔자', 'pertussis': '백일해', 'varicella': '수두', 'scarlet': '성홍열', 'syphilis': '매독'}

def detect(df):
    t = df['제목'].fillna('')
    share = {k: float(t.str.contains(p).mean()) for k, p in KW.items() if k in DIS}
    k = max(share, key=share.get); second = sorted(share.values())[-2]
    return k, share[k], second

def main():
    found = {}
    for f in sorted(glob.glob(str(FOLDER / '*.xlsx'))):
        df = pd.read_excel(f); k, s, s2 = detect(df)
        status = 'OK' if (s >= 0.15 and s >= 2 * s2) else '불확실'
        print(f'{pathlib.Path(f).name}: 기사 {len(df)}건, 내용상 질병={DIS[k]}(제목 포함 {s:.0%}, 다음 {s2:.0%}) {status}')
        if status != 'OK': continue
        found.setdefault(k, []).append(df)   # 같은 질병의 파일(기간을 나눠 받은 것 포함)은 합치고 식별자로 중복 제거
    for k, dfs in found.items():
        df = pd.concat(dfs, ignore_index=True)
        if k == 'influenza':   # 발생 자료가 계절성 인플루엔자이므로 조류·신종 인플루엔자 기사는 제외(제목 또는 본문에 해당 단어)
            df = df.drop_duplicates('뉴스 식별자')
            txt = df['제목'].fillna('') + ' ' + df['본문'].fillna('')
            bird = txt.str.contains(BIRD)
            print(f'   인플루엔자: 합친 기사 {len(df)}건 중 조류·신종 계열 {int(bird.sum())}건 제외 -> {int((~bird).sum())}건')
            df = df[~bird]
        d = pd.to_datetime(df['일자'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
        s = pd.DataFrame({'date': d, 'id': df['뉴스 식별자'].astype(str)}).dropna().drop_duplicates('id').groupby('date').size().rename('articles')
        s.to_csv(RAW / f'bigkinds_{k}_daily.csv', encoding='utf-8-sig'); print('저장', DIS[k], int(s.sum()), '건')
    missing = [DIS[k] for k in DIS if k not in found]
    if missing: print('못 찾은 질병(다시 내려받기 필요):', ', '.join(missing))

if __name__ == '__main__':
    main()
