"""연구 2 - 4단계: 사람 라벨과 규칙(axes.py)의 일치를 평가한다. 라벨링시트_L1이 채워진 뒤에 실행.
사용: python 04_eval_rule_vs_human.py [L1.xlsx] [LLM라벨.csv] [합의시트.xlsx] [출력 폴더]
(사람 라벨 -> 규칙·LLM과 비교 -> 합의 라벨이 있으면 합의 기준으로 규칙·LLM 평가)
평가 기준(사전 설정): 일치율 75% 이상이고 95% 구간 하한 70% 이상이면 '통과'(통합보고서 v6.3의 기존 기준과 같음).
라벨이 비어 있는 행은 제외하고, 제외 건수를 함께 보고한다.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from axes import AXIS_B

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return ctr - h, ctr + h

def kappa(a, b):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    cats = sorted(set(a) | set(b)); po = np.mean(a == b)
    pe = sum((np.mean(a == k) * np.mean(b == k)) for k in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan

def main():
    l1 = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else LAB / '라벨링시트_L1_200통화.xlsx'
    llm = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else LAB / 'LLM라벨_200통화.csv'
    cons = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else LAB / '합의시트_200통화.xlsx'
    out = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else PROC
    h = pd.read_excel(l1); key = pd.read_csv(LAB / '키_라벨러에게는_보여주지_말 것.csv')
    h = h.rename(columns={'문의 유형': 'type', '축 B 주된 목적': 'B', '축 B 함께 나온 목적(쉼표로 나열, 없으면 비움)': 'B_also'})
    d = h.merge(key, on=['번호', '통화ID'])
    done = d[d['type'].notna() & d['B'].notna()]
    print(f'라벨 완료 {len(done)}/{len(d)}건 (제외 {len(d) - len(done)})')
    res = []
    # 1) 문의 유형: 코드북 v5 대분류와 일치
    exp = d['대분류(A시민/B업무/N미분류)'].map({'A': '시민 건강 문의', 'B': '기관 업무 문의'})
    m = done.index[exp.loc[done.index].notna()]
    k = int((done.loc[m, 'type'] == exp.loc[m]).sum()); n = len(m); lo, hi = wilson(k, n)
    res.append({'평가': '문의 유형: 사람 라벨 vs 코드북 v5 대분류(미분류 제외)', 'n': n, '일치': k, '일치율(%)': k / n * 100 if n else np.nan, '95% 하한(%)': lo * 100, '95% 상한(%)': hi * 100})
    # 2) 축 B 주된 목적: 시민 건강 문의로 사람이 판단한 통화에서 규칙의 주된 목적과 비교
    cit = done[done['type'] == '시민 건강 문의']
    k = int((cit['B'] == cit['규칙의 주된 목적']).sum()); n = len(cit); lo, hi = wilson(k, n)
    res.append({'평가': '축 B 주된 목적: 사람 vs 규칙(동률 포함, 시민 건강 문의)', 'n': n, '일치': k, '일치율(%)': k / n * 100 if n else np.nan, '95% 하한(%)': lo * 100, '95% 상한(%)': hi * 100})
    # 3) 사람의 주된 목적이 규칙이 언급한 목적 안에 있는지(언급 여부)
    rules = pd.read_csv(PROC / 'calls_rule_labels_no_text.csv').set_index('통화ID')
    ok = [(r['B'] in AXIS_B) and (rules.loc[r['통화ID'], 'b_' + r['B']] > 0) for _, r in cit.iterrows()]
    k = int(np.sum(ok)); n = len(cit); lo, hi = wilson(k, n)
    res.append({'평가': '사람의 주된 목적을 규칙도 언급함(언급 포함)', 'n': n, '일치': k, '일치율(%)': k / n * 100 if n else np.nan, '95% 하한(%)': lo * 100, '95% 상한(%)': hi * 100})
    r = pd.DataFrame(res).round(1); r['판정'] = np.where((r['일치율(%)'] >= 75) & (r['95% 하한(%)'] >= 70), '통과', '보류'); r.to_csv(out / 'table_eval_rule_vs_human.csv', index=False, encoding='utf-8-sig')
    print(r.to_string(index=False))
    # 4) 목적별: 사람이 주된 목적으로 고른 통화에서 규칙이 그 목적을 언급한 비율(재현율), 규칙의 주된 목적이 그 목적일 때 사람과 같은 비율(정밀도)
    rows = []
    for t in AXIS_B:
        hm = cit[cit['B'] == t]; rp = cit[cit['규칙의 주된 목적'] == t]
        rec = np.mean([rules.loc[i, 'b_' + t] > 0 for i in hm['통화ID']]) * 100 if len(hm) else np.nan
        pre = (rp['B'] == t).mean() * 100 if len(rp) else np.nan
        rows.append({'목적': t, '사람이 주된 목적으로 고른 통화': len(hm), '규칙이 그 목적을 언급(%)': rec, '규칙의 주된 목적이 그 목적인 통화': len(rp), '그중 사람과 같음(%)': pre})
    pd.DataFrame(rows).round(1).to_csv(out / 'table_eval_by_purpose.csv', index=False, encoding='utf-8-sig')
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    # 5) 사람 vs 로컬 LLM (사람이 독립적으로 먼저 라벨링한 결과와 LLM 결과의 일치)
    if llm.exists():
        L = pd.read_csv(llm).rename(columns={'문의 유형': 'type_l', '축 B 주된 목적': 'B_l'})[['번호', 'type_l', 'B_l']]
        j = h[['번호', 'type', 'B']].merge(L, on='번호').dropna(subset=['type', 'B'])
        if len(j):
            rows = []
            for nm_, x, y in (('문의 유형', j.type, j.type_l), ('축 B 주된 목적', j.B, j.B_l)):
                k = int((x == y).sum()); lo, hi = wilson(k, len(j))
                rows.append({'항목': nm_, 'n': len(j), '일치율(%)': k / len(j) * 100, '95% 하한(%)': lo * 100, '95% 상한(%)': hi * 100, 'kappa': kappa(x, y)})
            pd.DataFrame(rows).round(2).to_csv(out / 'table_eval_human_vs_llm.csv', index=False, encoding='utf-8-sig')
            print('사람 vs LLM'); print(pd.DataFrame(rows).round(2).to_string(index=False))
    # 6) 합의 라벨이 있으면: 합의를 기준으로 규칙·LLM(·사람 초안) 평가
    if cons.exists():
        C = pd.read_excel(cons)
        C = C.rename(columns={'합의 문의 유형': 'type_c', '합의 축 B 주된 목적': 'B_c'}).dropna(subset=['type_c', 'B_c'])
        if len(C):
            C = C.merge(key[['번호', '규칙의 주된 목적']], on='번호').merge(L, on='번호') if llm.exists() else C.merge(key[['번호', '규칙의 주된 목적']], on='번호')
            C = C.merge(h[['번호', 'B']], on='번호', suffixes=('', '_h'))
            rows = []
            citc = C[C['type_c'] == '시민 건강 문의']
            for nm_, col in (('규칙(키워드)', '규칙의 주된 목적'), ('로컬 LLM', 'B_l'), ('사람 초안(합의 전)', 'B')):
                if col in citc.columns:
                    k = int((citc[col] == citc['B_c']).sum()); n = len(citc); lo, hi = wilson(k, n)
                    rows.append({'평가 대상': nm_, '기준': '합의 라벨, 축 B 주된 목적(시민 건강 문의)', 'n': n, '일치': k, '일치율(%)': k / n * 100, '95% 하한(%)': lo * 100, '95% 상한(%)': hi * 100})
            r6 = pd.DataFrame(rows).round(1); r6['판정'] = np.where((r6['일치율(%)'] >= 75) & (r6['95% 하한(%)'] >= 70), '통과', '보류')
            r6.to_csv(out / 'table_eval_vs_consensus.csv', index=False, encoding='utf-8-sig'); print('합의 기준 평가'); print(r6.to_string(index=False))

if __name__ == '__main__':
    main()
