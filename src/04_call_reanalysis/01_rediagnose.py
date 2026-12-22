"""연구 2 - 1단계: 기존 데이터 재진단. 시민 건강 문의와 기관 업무 문의가 얼마나 섞여 있는지, 어떻게 다른지 본다.
입력: 팀 전처리본 + 코드북 v5 배정. 출력: data_processed/table_*.csv, figures/fig_*.png (집계만, 통화 원문 없음)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
SLATE, TEAL, CORAL, GRAY = '#1F3B44', '#0E8C86', '#EE6352', '#9CA3AF'

c = load_calls(with_text=False)
cb = load_codebook(); name = dict(zip(cb['code_id'], cb['code_name'])); name['미분류'] = '미분류(재배정 후에도 노이즈)'
N = len(c); print('통화', N)
c['대분류'] = c['major'].map(MAJOR)

# 1) 대분류별 규모와 통화 형태
prof = c.groupby('대분류').agg(통화수=('통화ID', 'size'), 발화수_중앙값=('n_turn', 'median'), 글자수_중앙값=('n_char', 'median'),
                            글자수_합=('n_char', 'sum'), 고객발화_비중=('n_cust_turn', 'sum'), 전체발화=('n_turn', 'sum'),
                            마스킹_평균=('n_mask', 'mean'), 날짜표시_통화=('has_date_mask', 'mean')).reset_index()
prof['통화 비중(%)'] = prof['통화수'] / N * 100
prof['상담 분량 비중(%)'] = prof['글자수_합'] / c['n_char'].sum() * 100
prof['고객 발화 비중(%)'] = prof['고객발화_비중'] / prof['전체발화'] * 100
prof['날짜 마스킹 포함 통화(%)'] = prof['날짜표시_통화'] * 100
prof = prof[['대분류', '통화수', '통화 비중(%)', '상담 분량 비중(%)', '발화수_중앙값', '글자수_중앙값', '고객 발화 비중(%)', '마스킹_평균', '날짜 마스킹 포함 통화(%)']].round(1)
prof.to_csv(PROC / 'table_major_profile.csv', index=False, encoding='utf-8-sig'); print(prof.to_string(index=False))

# 2) 원래 출처(AI Hub 분류 파일)와 대분류
src = pd.crosstab(c['출처파일'], c['대분류']); src['합계'] = src.sum(axis=1)
srcp = (src.drop(columns='합계').div(src['합계'], axis=0) * 100).round(1)
out = src.join(srcp, rsuffix=' (%)'); out.to_csv(PROC / 'table_major_by_source.csv', encoding='utf-8-sig'); print(out.to_string())

# 3) v5 코드별 규모
cp = c.groupby('v5_code').agg(통화수=('통화ID', 'size'), 발화수_중앙값=('n_turn', 'median'), 글자수_중앙값=('n_char', 'median'), 글자수_합=('n_char', 'sum')).reset_index()
cp['코드명'] = cp['v5_code'].map(name); cp['대분류'] = cp['v5_code'].map(dict(zip(cb['code_id'], cb['major']))).map(MAJOR).fillna('미분류(노이즈)')
cp['통화 비중(%)'] = (cp['통화수'] / N * 100).round(1); cp['상담 분량 비중(%)'] = (cp['글자수_합'] / c['n_char'].sum() * 100).round(1)
cp = cp.sort_values('통화수', ascending=False)[['v5_code', '코드명', '대분류', '통화수', '통화 비중(%)', '상담 분량 비중(%)', '발화수_중앙값', '글자수_중앙값']]
cp.to_csv(PROC / 'table_code_profile.csv', index=False, encoding='utf-8-sig')

# 그림 1: 출처 파일별 대분류 구성
order = src.sort_values('합계', ascending=True).index
fig, ax = plt.subplots(figsize=(8.2, 4.2)); left = np.zeros(len(order))
for k, col in (('코로나19 시민 문의', TEAL), ('감염병 감시 시스템 업무', SLATE), ('미분류(노이즈)', GRAY)):
    v = (srcp.loc[order, k] if k in srcp.columns else pd.Series(0, index=order)).values
    ax.barh(order, v, left=left, color=col, label=k, height=0.65); left += v
ax.set_xlim(0, 100); ax.set_xlabel('통화 비중(%)'); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for i, o in enumerate(order): ax.text(101, i, f"{int(src.loc[o,'합계']):,}통화", va='center', fontsize=7.5, color='#555')
plt.tight_layout(); plt.savefig(FIG / 'fig_major_by_source.png', dpi=200); plt.close()

# 그림 2: 통화 수 비중 vs 상담 분량 비중
fig, ax = plt.subplots(figsize=(6.4, 2.6)); x = np.arange(len(prof)); w = 0.38
ax.bar(x - w / 2, prof['통화 비중(%)'], w, color=TEAL, label='통화 수 비중'); ax.bar(x + w / 2, prof['상담 분량 비중(%)'], w, color=CORAL, label='상담 분량(글자 수) 비중')
ax.set_xticks(x); ax.set_xticklabels(prof['대분류'], fontsize=8); ax.set_ylabel('%'); ax.legend(frameon=False, fontsize=8)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / 'fig_major_share.png', dpi=200); plt.close()
c.drop(columns=['대분류']).to_csv(PROC / 'calls_features_no_text.csv', index=False, encoding='utf-8-sig')
print('done')
