"""연구 2 - 2·3단계: 토픽 재해석과 2축 코드북 초안 적용(규칙 기반 파일럿).
- 축 B(문의 목적): 고객 발화의 키워드 규칙(axes.py). 통화 1건에 여러 목적이 있을 수 있어 '언급 여부'와 '주된 목적'(가장 많이 나온 목적, 동률은 복합)을 모두 센다.
- 축 A(질병·건강 주제): 고객 발화의 질병 키워드.
- 규칙은 사람 라벨링으로 검증하기 전의 초안이므로, 결과는 '규칙이 본 분포'이다. 코드북 v5 코드와의 일치(타당성 점검)도 함께 낸다.
출력은 집계만(통화 원문 없음).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from axes import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False

c = load_calls()
B, A = list(AXIS_B), list(AXIS_A)
for k in B: c['b_' + k] = c['cust_text'].apply(lambda t: len(AXIS_B_RE[k].findall(t)))
for k in A: c['a_' + k] = c['cust_text'].apply(lambda t: len(AXIS_A_RE[k].findall(t)))
c['work'] = c['cust_text'].apply(work_hits)
bc = ['b_' + k for k in B]
c['n_b'] = (c[bc] > 0).sum(axis=1)
mx = c[bc].max(axis=1); ties = c[bc].eq(mx, axis=0).sum(axis=1)
c['b_primary'] = c[bc].idxmax(axis=1).str[2:]
c.loc[mx == 0, 'b_primary'] = '없음'; c.loc[(ties > 1) & (mx > 0), 'b_primary'] = '복합(동률)'
c['대분류'] = c['major'].map(MAJOR)

# ---------------------------------------------------------------- 표 1: 축 B 언급 비율 (대분류별)
rows = []
for m, g in c.groupby('대분류'):
    r = {'대분류': m, '통화수': len(g), '목적 1개 이상 언급(%)': (g.n_b > 0).mean() * 100, '평균 목적 수': g.n_b.mean(), '업무 신호어 포함(%)': (g.work > 0).mean() * 100}
    for k in B: r[k + '(%)'] = (g['b_' + k] > 0).mean() * 100
    rows.append(r)
t1 = pd.DataFrame(rows).round(1); t1.to_csv(PROC / 'table_axisB_mention_by_major.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 표 2: 시민 건강 문의(코드북 v5 대분류 A)의 주된 목적, 코드별
a = c[c.major == 'A'].copy()
order_b = B + ['복합(동률)', '없음']
t2 = pd.crosstab(a['v5_code'], a['b_primary']).reindex(columns=order_b, fill_value=0)
t2p = (t2.div(t2.sum(axis=1), axis=0) * 100).round(1)
cb = load_codebook(); nm = dict(zip(cb['code_id'], cb['code_name']))
t2p.insert(0, '통화수', t2.sum(axis=1)); t2p.insert(0, '코드명', [nm[i] for i in t2p.index])
t2p.to_csv(PROC / 'table_axisB_primary_by_code.csv', encoding='utf-8-sig')
tot = (a['b_primary'].value_counts().reindex(order_b, fill_value=0))
t2all = pd.DataFrame({'통화수': tot, '비중(%)': (tot / len(a) * 100).round(1)}); t2all.to_csv(PROC / 'table_axisB_primary_all_citizen.csv', encoding='utf-8-sig')

# ---------------------------------------------------------------- 표 3: 코드북 v5 코드와의 일치(타당성 점검)
rows = []
for code, g in a.groupby('v5_code'):
    pr, sec = CROSSWALK[code]
    rows.append({'코드': code, '코드명': nm[code], '통화수': len(g), '기대한 주된 목적': pr, '규칙의 주된 목적이 기대와 같음(%)': (g.b_primary == pr).mean() * 100,
                 '기대 목적(주+함께) 안에 있음(%)': g.b_primary.isin([pr] + sec).mean() * 100,
                 '기대한 주된 목적을 언급(%)': (g['b_' + pr] > 0).mean() * 100})
t3 = pd.DataFrame(rows).round(1); t3.to_csv(PROC / 'table_axisB_vs_codebook_v5.csv', index=False, encoding='utf-8-sig')
tot_ok = float(np.mean([c_ for c_ in a.apply(lambda r: r.b_primary in [CROSSWALK[r.v5_code][0]] + CROSSWALK[r.v5_code][1], axis=1)]) * 100)
print('시민 문의 전체: 기대 목적(주+함께) 안에 있음 %.1f%%' % tot_ok)

# ---------------------------------------------------------------- 표 4: 미분류(노이즈) 재진단
n = c[c.major == 'N'].copy()
n['후보'] = np.where(n.work >= 2, '기관 업무 문의 후보(업무 신호어 2개 이상)',
             np.where((n.work == 0) & (n.n_b > 0), '시민 건강 문의 후보(업무 신호어 없음, 목적 언급 있음)', '불명(그 밖)'))
t4 = n['후보'].value_counts().rename_axis('후보').reset_index(name='통화수'); t4['비중(%)'] = (t4['통화수'] / len(n) * 100).round(1)
t4.to_csv(PROC / 'table_noise_rediagnosis.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 표 5: 축 A 질병·건강 주제 언급
def a_table(df, label):
    r = {'집단': label, '통화수': len(df)}
    for k in A: r[k] = int((df['a_' + k] > 0).sum())
    return r
t5 = pd.DataFrame([a_table(c, '전체'), a_table(a, '시민 건강 문의(A)'), a_table(c[c.major == 'B'], '기관 업무 문의(B)'), a_table(c[c.major == 'N'], '미분류')])
t5.to_csv(PROC / 'table_axisA_mentions.csv', index=False, encoding='utf-8-sig')
# 연구 1의 5종 개별 언급
five = {'인플루엔자(독감)': r'독감|인플루엔자', '백일해': r'백일해', '수두': r'수두', '성홍열': r'성홍열', '매독': r'매독'}
import re as _re
t5b = pd.DataFrame([{'질병(연구 1)': k, '언급 통화 수(전체)': int(c.cust_text.str.contains(v).sum()), '시민 건강 문의(A)': int(a.cust_text.str.contains(v).sum()),
                      '상담사 발화에서만 언급': int(((~c.cust_text.str.contains(v)) & c.agent_text.str.contains(v)).sum())} for k, v in five.items()])
t5b.to_csv(PROC / 'table_axisA_study1_five_diseases.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 표 6: 연구 1 정보 목적과 축 B 대조
S1 = ROOT.parent / '연구1_사회분석' / 'data_processed' / 'table_related_purpose_share.csv'
MAP = {'예방접종·백신': '예방·건강관리', '증상': '검사·진단', '검사·진단': '검사·진단', '치료·진료': '치료·의료이용', '전염·기간': '감염·전파',
       '격리·등교': '일상생활 영향', '발생·뉴스': '정보 불확실성', '다른 질병·비교': '(해당 없음)', '다른 뜻·투자': '(해당 없음)', '기타': '(해당 없음)'}
if S1.exists():
    r1 = pd.read_csv(S1); r1 = r1[(r1.window == 'all') & (r1.disease.isin(['influenza', 'pertussis']))]
    r1['축B'] = r1['purpose'].map(MAP)
    r1s = r1.groupby(['disease', '축B'])['share'].sum().unstack('disease').fillna(0)
    r1s['연구 1 검색어(인플루엔자·백일해 평균, %)'] = r1s.mean(axis=1)
    cmp = pd.DataFrame({'연구 1 검색어(인플루엔자·백일해 평균, %)': r1s['연구 1 검색어(인플루엔자·백일해 평균, %)']})
    cmp['상담 시민 문의 주된 목적(%)'] = t2all['비중(%)']
    cmp['상담 시민 문의 목적 언급(%)'] = [(a['b_' + k] > 0).mean() * 100 if k in B else np.nan for k in cmp.index]
    cmp = cmp.reindex(B + ['(해당 없음)']).round(1); cmp.to_csv(PROC / 'table_study1_vs_axisB.csv', encoding='utf-8-sig')

# ---------------------------------------------------------------- 표 7: 축 B 7개에 없는 후보 신호(시민 건강 문의 안에서)
GAP = {'격리': r'격리', '가능 여부를 묻는 말(~해도 되나요 등)': r'되나요|돼요|가능한가요|가능해요|해도 되|가도 되|괜찮', '기간·시점을 묻는 말': r'언제|며칠|기간|몇 ?일',
       '비용·무료 여부': r'비용|무료|얼마', '서류·확인서': r'서류|확인서|증명서|진단서|소견서'}
rows = []
for n_, p_ in GAP.items():
    m = a.cust_text.str.contains(p_)
    rows.append({'신호': n_, '언급 통화 수': int(m.sum()), '시민 건강 문의 중 비중(%)': m.mean() * 100,
                 '그 통화 중 기존 7목적 어느 것도 없음(%)': (a.loc[m, bc].sum(axis=1) == 0).mean() * 100})
t7 = pd.DataFrame(rows).round(1); t7.to_csv(PROC / 'table_axisB_gap_signals.csv', index=False, encoding='utf-8-sig')
gm = a.cust_text.str.contains('격리'); print('격리 언급 통화의 v5 코드:', a[gm].v5_code.value_counts().head(5).to_dict())
print('시민 문의 중 7목적 어느 것도 없음', int((a[bc].sum(axis=1) == 0).sum()))

# ---------------------------------------------------------------- 그림: 코드별 주된 목적
fig, ax = plt.subplots(figsize=(8.6, 4.6))
cols = ['#0E8C86', '#EE6352', '#1F3B44', '#C27A0E', '#7FA3C9', '#8E3B8E', '#6B7280', '#D1D5DB', '#F3F4F6']
codes = list(t2p.index)
vals = t2p[order_b].values
y = np.arange(len(codes))[::-1]; left = np.zeros(len(codes))
for j, (k, col) in enumerate(zip(order_b, cols)):
    ax.barh(y, vals[:, j], left=left, color=col, label=k, height=0.7); left += vals[:, j]
ax.set_yticks(y); ax.set_yticklabels([f"{i} {nm[i][:18]}" for i in codes], fontsize=8); ax.set_xlim(0, 100); ax.set_xlabel('통화 비중(%)')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.12), ncol=5, frameon=False, fontsize=7.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / 'fig_axisB_primary_by_code.png', dpi=200); plt.close()

# 그림: 시민 건강 문의 전체 주된 목적 / 언급
fig, ax = plt.subplots(figsize=(6.6, 2.9)); x = np.arange(len(B)); w = 0.38
ax.bar(x - w / 2, [(a['b_' + k] > 0).mean() * 100 for k in B], w, color='#0E8C86', label='목적을 언급한 통화(복수 가능)')
ax.bar(x + w / 2, [t2all.loc[k, '비중(%)'] for k in B], w, color='#EE6352', label='주된 목적으로 분류된 통화')
ax.set_xticks(x); ax.set_xticklabels(B, fontsize=7.5); ax.set_ylabel('%'); ax.legend(frameon=False, fontsize=8)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / 'fig_axisB_citizen.png', dpi=200); plt.close()

# 사람 라벨링 시트와 규칙 결과를 함께 쓰려고 통화별 규칙 결과(원문 없음) 저장
keep = ['통화ID', 'v5_code', 'major', 'n_b', 'b_primary', 'work'] + bc + ['a_' + k for k in A]
c[keep].to_csv(PROC / 'calls_rule_labels_no_text.csv', index=False, encoding='utf-8-sig')
for f in ('table_axisB_mention_by_major', 'table_axisB_primary_all_citizen', 'table_noise_rediagnosis', 'table_axisA_study1_five_diseases', 'table_axisA_mentions', 'table_study1_vs_axisB'):
    print('==', f); print(pd.read_csv(PROC / f'{f}.csv').to_string(index=False))
print(t3.to_string(index=False))
