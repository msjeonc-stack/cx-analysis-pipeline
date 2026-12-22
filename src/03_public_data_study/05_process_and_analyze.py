"""연구 1 - 5단계: 수집 자료를 월·주 단위로 정렬하고 분석한다. (질병·기간은 config.py)
입력: ../data_raw   출력: ../data_processed (표), ../figures (그림)
분석 원칙(재설계보고서 3부 연구 1): 값의 크기를 서로 비교하지 않고 변화 방향과 시점을 본다.
상관·시차는 기술용 요약이며 인과나 효과로 해석하지 않는다.
"""
import sys, json, re, datetime as dt, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import *
for p in (PROC, FIG): p.mkdir(exist_ok=True)
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
M0, M1 = pd.Period(PERIOD_START, 'M'), pd.Period(PERIOD_END, 'M')
NAVY, RED, TEAL, GRAY, AMB = '#06365F', '#EC1C3C', '#0E8C86', '#9CA3AF', '#C27A0E'
idx = pd.period_range(M0, M1, freq='M')

def num(x):
    x = str(x).replace(',', '').strip()
    return float(x) if re.fullmatch(r'-?\d+(\.\d+)?', x) else np.nan

# ---------------------------------------------------------------- 발생·감시
def kdca_week_start(y):
    j = dt.date(y, 1, 1); return j - dt.timedelta(days=(j.weekday() + 1) % 7)

def load_ili():
    d = json.load(open(RAW / 'kdca_influenza_ili_weekly.json', encoding='utf-8'))['value']['data']
    rows = []
    for r in d:
        y1 = int(re.search(r'(\d{4})-(\d{4})', r['TITLE']).group(1))
        vals = [num(v) for v in r['VALUE'].split('`')]
        n1 = (kdca_week_start(y1 + 1) - kdca_week_start(y1)).days // 7
        wk = list(range(36, n1 + 1)) + list(range(1, 36))
        for i, v in enumerate(vals):
            if i >= len(wk): break
            w = wk[i]; yr = y1 if w >= 36 else y1 + 1
            rows.append({'week_start': pd.Timestamp(kdca_week_start(yr) + dt.timedelta(weeks=w - 1)), 'ili': v})
    return pd.DataFrame(rows).dropna().drop_duplicates('week_start').sort_values('week_start')

def week_to_month_mean(s, shift):      # shift: 주 시작일에서 주 중간으로 옮길 일수(KDCA·Google 모두 일요일 시작 -> +3일)
    s = s.copy(); s.index = (s.index + pd.Timedelta(days=shift)).to_period('M'); return s.groupby(level=0).mean()

ili = load_ili(); ili = ili[ili.week_start >= pd.Timestamp('2023-09-01')]
occ_sel = pd.read_csv(RAW / 'kdca_monthly_selected.csv', index_col=0); occ_sel.index = pd.PeriodIndex(occ_sel.index, freq='M')
occ_m = {k: (week_to_month_mean(ili.set_index('week_start')['ili'], 3) if k == 'influenza' else occ_sel[k]) for k in DIS}

trend_w, rel_scale = {}, {}
for k in DIS:
    f = RAW / f'trends_{k}_weekly.csv'
    if f.exists():
        t = pd.read_csv(f, index_col=0, parse_dates=True); trend_w[k] = t[BASE[k]]
        rel_scale[k] = 1.0 if k == 'influenza' else float(t[BASE[k]].mean() / t['독감'].mean())   # 같은 요청 안의 '독감' 평균 대비
wiki = pd.read_csv(RAW / 'wikipedia_pageviews_daily.csv', parse_dates=['date'])
press = pd.read_csv(RAW / 'kdca_press_titles.csv', parse_dates=['date'])
press['zoonotic'] = press.title.str.contains('조류|동물인플루엔자|신·변종|대유행|가금류|인체감염증')
press_all = press.copy(); press = press[~press.zoonotic].reset_index(drop=True)

def monthly_sum(df, col):
    s = df.set_index('date')[col].resample('MS').sum(); s.index = s.index.to_period('M'); return s

# 선택 지표(파일이 있을 때만): 네이버 데이터랩, 빅카인즈
extra_w = {}
for k in DIS:
    f = RAW / f'naver_{k}_weekly.csv'
    if f.exists(): extra_w[(k, 'naver')] = pd.read_csv(f, index_col=0, parse_dates=True)[k]
extra_m = {}
for k in DIS:
    f = RAW / f'bigkinds_{k}_daily.csv'
    if f.exists():
        d = pd.read_csv(f, parse_dates=['date']); extra_m[(k, 'bigkinds')] = monthly_sum(d, 'articles')

M = {}
for k in DIS:
    d = pd.DataFrame(index=idx)
    d['occurrence'] = occ_m[k].reindex(idx)
    if k in trend_w: d['search'] = week_to_month_mean(trend_w[k], 3).reindex(idx)
    d['wiki'] = monthly_sum(wiki[wiki.disease == k], 'views').reindex(idx)
    if (k, 'naver') in extra_w: d['naver'] = week_to_month_mean(extra_w[(k, 'naver')], 3).reindex(idx)
    if (k, 'bigkinds') in extra_m: d['bigkinds'] = extra_m[(k, 'bigkinds')].reindex(idx)
    M[k] = d; d.to_csv(PROC / f'monthly_aligned_{k}.csv', encoding='utf-8-sig')

LAB = {'occurrence': '발생·감시', 'search': '검색 관심(Google)', 'wiki': '위키백과 조회', 'naver': '검색 관심(네이버)', 'bigkinds': '언론 기사 수(빅카인즈)'}
COL = {'occurrence': NAVY, 'search': RED, 'wiki': TEAL, 'naver': '#2DB400', 'bigkinds': AMB}

# ---------------------------------------------------------------- 1. 자료 점검표
cov = []
for k in DIS:
    for c in M[k].columns:
        cov.append({'질병': DIS[k], '지표': LAB[c], '관측 월 수': int(M[k][c].notna().sum()), '최소': M[k][c].min(), '최대': M[k][c].max()})
pd.DataFrame(cov).to_csv(PROC / 'table_data_coverage.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 2. 질병별 추이 그림
def rescale(s): return 100 * s / s.max() if s.max() > 0 else s
for k in DIS:
    d = M[k]; x = d.index.to_timestamp(); cols = [c for c in d.columns if d[c].notna().any()]
    fig, axes = plt.subplots(len(cols), 1, figsize=(8.2, 1.7 * len(cols) + 0.5), sharex=True)
    axes = np.atleast_1d(axes); pr = press[press.disease == k]
    for ax, c in zip(axes, cols):
        ax.fill_between(x, rescale(d[c]).values, color=COL[c], alpha=0.18, lw=0); ax.plot(x, rescale(d[c]).values, color=COL[c], lw=1.6)
        for dd in pr.date: ax.axvline(dd, color=GRAY, lw=0.7, ls=(0, (2, 2)), alpha=0.9)
        ax.set_ylabel(LAB[c], fontsize=8, rotation=0, ha='right', va='center', labelpad=6)
        ax.set_ylim(0, 108); ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=7.5, length=0)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#E5E7EB'); ax.spines['bottom'].set_color('#E5E7EB'); ax.grid(axis='y', color='#E5E7EB', lw=0.6)
    axes[0].set_title(f'{DIS[k]}: 발생·관심·공식 안내 시점 (각 지표 최댓값=100, 점선=질병관리청 보도자료 {len(pr)}건)', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(FIG / f'fig_trend_{k}.png', dpi=200, facecolor='white'); plt.close(fig)

# 질병 간 검색 규모(독감 대비, Google) - 크기 비교가 아니라 선정 근거 확인용
if rel_scale:
    fig, ax = plt.subplots(figsize=(6.2, 2.4)); ks = [k for k in DIS if k in rel_scale]
    ax.barh([DIS[k] for k in ks][::-1], [rel_scale[k] for k in ks][::-1], color=RED, height=0.55)
    for i, k in enumerate(ks[::-1]): ax.text(rel_scale[k] + 0.01, i, f'{rel_scale[k]:.3f}' if rel_scale[k] < 0.1 else f'{rel_scale[k]:.2f}', va='center', fontsize=8)
    ax.set_xlabel("Google 검색 지수 평균(‘독감’ 평균 = 1)", fontsize=8); ax.tick_params(labelsize=8, length=0)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / 'fig_search_scale.png', dpi=200, facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- 3. 발생-관심 시차 상관
def lagcorr(a, b, lags, minn=12):
    out = []
    for L in lags:   # L>0: 발생 t 와 관심 t+L 을 짝지음(관심이 L만큼 뒤)
        x, y = a.align(b.shift(-L), join='inner'); ok = x.notna() & y.notna()
        if ok.sum() >= minn: out.append((L, x[ok].corr(y[ok], method='spearman'), int(ok.sum())))
    return pd.DataFrame(out, columns=['lag', 'rho', 'n'])
lag_rows = []; lag_curves = {}
for k in DIS:
    d = M[k]
    for tgt in [c for c in d.columns if c != 'occurrence' and d[c].notna().sum() > 12]:
        r = lagcorr(d['occurrence'], d[tgt], range(-3, 4)); lag_curves[(k, tgt)] = r
        if r.empty: continue
        b = r.loc[r.rho.idxmax()]; r0 = r[r.lag == 0].iloc[0]
        lag_rows.append({'질병': DIS[k], '비교 지표': LAB[tgt], '동시 상관(Spearman)': round(r0.rho, 2), '최대 상관': round(b.rho, 2), '최대 상관 시차(개월, +는 관심이 뒤)': int(b.lag), '관측 월 수': int(b.n)})
# 인플루엔자 주 단위
if 'influenza' in trend_w:
    wk = ili.set_index('week_start')['ili']; x, y = wk.align(trend_w['influenza'], join='inner'); x = x[x.index >= '2024-01-01']; y = y[y.index >= '2024-01-01']
    rw = []
    for L in range(-6, 7):
        xx, yy = x.align(y.shift(-L), join='inner'); ok = xx.notna() & yy.notna(); rw.append((L, xx[ok].corr(yy[ok], method='spearman'), int(ok.sum())))
    rw = pd.DataFrame(rw, columns=['lag', 'rho', 'n']); b = rw.loc[rw.rho.idxmax()]
    lag_rows.append({'질병': '인플루엔자', '비교 지표': 'Google 검색(주 단위)', '동시 상관(Spearman)': round(rw[rw.lag == 0].rho.iloc[0], 2), '최대 상관': round(b.rho, 2), '최대 상관 시차(개월, +는 관심이 뒤)': int(b.lag), '관측 월 수': int(b.n)})
pd.DataFrame(lag_rows).to_csv(PROC / 'table_lag_correlation.csv', index=False, encoding='utf-8-sig')
ks = [k for k in DIS if (k, 'search') in lag_curves and not lag_curves[(k, 'search')].empty]
fig, axes = plt.subplots(1, len(ks), figsize=(8.2, 2.4), sharey=True)
for ax, k in zip(np.atleast_1d(axes), ks):
    r = lag_curves[(k, 'search')]; ax.axhline(0, color='#E5E7EB', lw=1); ax.plot(r.lag, r.rho, marker='o', ms=4, color=RED, lw=1.6)
    ax.axvline(0, color=GRAY, lw=0.7, ls=(0, (2, 2))); ax.set_title(DIS[k], fontsize=9); ax.tick_params(labelsize=7.5)
    ax.set_xlabel('시차(개월, +는 관심이 뒤)', fontsize=7.5, color='#6B7280')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
np.atleast_1d(axes)[0].set_ylabel('Spearman 상관', fontsize=8); np.atleast_1d(axes)[0].set_ylim(-0.6, 1.0)
fig.suptitle('발생과 Google 검색 관심의 시차 상관(월 단위)', fontsize=9, x=0.02, ha='left'); fig.tight_layout(); fig.savefig(FIG / 'fig_lag_correlation.png', dpi=200, facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- 4. 발생·관심 조합(가설 분류)
def tercile_label(s):
    lo, hi = s.quantile([1 / 3, 2 / 3]); return s.apply(lambda v: np.nan if np.isnan(v) else ('높음' if v >= hi else ('낮음' if v <= lo else '중간')))
combo_rows = []
for k in DIS:
    if 'search' not in M[k]: continue
    d = M[k].dropna(subset=['occurrence', 'search']); o = tercile_label(d['occurrence']); s = tercile_label(d['search'])
    lab = pd.Series('중간 구간 포함', index=d.index)
    lab[(o == '높음') & (s == '낮음')] = '발생 ↑, 관심 낮음'; lab[(o == '낮음') & (s == '높음')] = '발생 낮음, 관심 ↑'
    lab[(o == '높음') & (s == '높음')] = '발생·관심 모두 ↑'; lab[(o == '낮음') & (s == '낮음')] = '발생·관심 모두 낮음'
    cnt = lab.value_counts()
    for key in ['발생·관심 모두 ↑', '발생 ↑, 관심 낮음', '발생 낮음, 관심 ↑', '발생·관심 모두 낮음', '중간 구간 포함']:
        ms = [str(p) for p in lab[lab == key].index]
        combo_rows.append({'질병': DIS[k], '조합': key, '월 수': int(cnt.get(key, 0)), '해당 월': ', '.join(ms)})
pd.DataFrame(combo_rows).to_csv(PROC / 'table_combination.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 5. 관련 검색어의 정보 목적
PUR_RULES = [('다른 뜻·투자', r'압력|손실|펌프|관련주|테마주|주가|디시|영어|뜻'),
             ('다른 질병·비교', r'코로나|대상 포진|홍역|수족구|파상풍|디프테리아|감기|조류|감염병|풍진|두창|천연두|스페인|임질|에이즈|hiv|클라미디아|헤르페스|성병|독감|인플루엔자|수두|백일해|성홍열|매독'),
             ('예방접종·백신', r'접종|백신|주사|tdap|mmr|예방'),
             ('검사·진단', r'검사|키트|진단|검진|수치'),
             ('증상', r'증상|발열|기침|인후통|가래|초기|콧물|구토|발진|물집|수포|흉터|사진|반응'),
             ('치료·진료', r'치료|약|타미플루|처방|항생제|해열|연고|병원|수액|페니실린'),
             ('전염·기간', r'전염|감염|잠복|옮|기간|며칠|원인|바이러스|이유|경로|걸리'),
             ('격리·등교', r'격리|등교|등원|출석|결석|학교|어린이집|유치원'),
             ('발생·뉴스', r'유행|확산|환자|사망|뉴스|현황|주의보|급증|발생|증가|사태|확진|통계')]
def purpose_of(q):
    for name, pat in PUR_RULES:
        if re.search(pat, q, re.I): return name
    return '기타'
rqf = RAW / 'trends_related_queries.csv'
if rqf.exists():
    rq = pd.read_csv(rqf); rq = rq[rq['type'] == 'top'].copy()
    # 질병 자신의 이름을 포함한 말에서는 '다른 질병' 규칙이 자기 이름에 걸리지 않게 처리
    def purpose_self(r):
        q = str(r['query']).replace(BASE[r['disease']], '').replace(DIS[r['disease']], '')
        return purpose_of(q) if q.strip() else '기타'
    rq['purpose'] = rq.apply(purpose_self, axis=1)
    rq.to_csv(PROC / 'related_queries_classified.csv', index=False, encoding='utf-8-sig')
    g = rq.groupby(['disease', 'window', 'purpose'])['value'].sum().reset_index()
    g['share'] = g.groupby(['disease', 'window'])['value'].transform(lambda v: 100 * v / v.sum()); g['질병'] = g['disease'].map(DIS)
    g.round(1).to_csv(PROC / 'table_related_purpose_share.csv', index=False, encoding='utf-8-sig')
    order = ['예방접종·백신', '증상', '검사·진단', '치료·진료', '전염·기간', '격리·등교', '발생·뉴스', '다른 질병·비교', '다른 뜻·투자', '기타']
    cmap = {'증상': '#06365F', '예방접종·백신': '#EC1C3C', '검사·진단': '#0E8C86', '치료·진료': '#C27A0E', '전염·기간': '#7BA3C9', '격리·등교': '#6B7280', '발생·뉴스': '#9B2C86', '다른 질병·비교': '#B8B8B8', '다른 뜻·투자': '#E5E7EB', '기타': '#F3F4F6'}
    kk = [k for k in DIS if ((g.disease == k).any())]
    fig, ax = plt.subplots(figsize=(8.2, 0.52 * len(kk) * 2 + 1.2))
    ypos = []; labs = []; y = 0
    for k in kk[::-1]:
        for w, wl in (('peak', '유행기'), ('all', '전체 기간')):
            left = 0
            for p in order:
                v = g[(g.disease == k) & (g.window == w) & (g.purpose == p)]['share'].sum()
                ax.barh(y, v, left=left, color=cmap[p], height=0.7, label=p if y == 0 else None); left += v
            ypos.append(y); labs.append(f'{DIS[k]} {wl}'); y += 1
        y += 0.5
    ax.set_yticks(ypos); ax.set_yticklabels(labs, fontsize=8); ax.set_xlim(0, 100); ax.tick_params(labelsize=8, length=0)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, ncol=5, fontsize=7.5, loc='lower center', frameon=False)
    ax.set_title('질병명과 함께 검색된 말의 정보 목적 분포(관련 검색어 상위, %)', fontsize=9, loc='left')
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG / 'fig_purpose_share.png', dpi=200, facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- 6. 공식 안내(보도자료)와 관심
PURP_KW = {'예방접종·백신': r'접종|백신', '검사·진단': r'검사|진단|검출', '증상·진료·치료': r'증상|진료|치료|항바이러스|약제|의심',
           '예방수칙·위생': r'예방수칙|손씻기|마스크|위생|예방', '발생·유행 현황': r'발생|유행|증가|주의보|경보|급증|사망', '격리·등교': r'격리|등교|등원|학교|어린이집'}
press = press.sort_values('date').copy()
press['categories'] = press.title.apply(lambda t: ', '.join([k for k, pat in PURP_KW.items() if re.search(pat, t)]) or '기타')
rows = []
for _, r in press.iterrows():
    if r.disease not in trend_w: continue
    s_ = trend_w[r.disease]; t = r.date
    pre = s_[(s_.index > t - pd.Timedelta(days=28)) & (s_.index <= t)]; post = s_[(s_.index > t) & (s_.index <= t + pd.Timedelta(days=28))]
    win = s_[(s_.index >= t - pd.Timedelta(days=182)) & (s_.index <= t + pd.Timedelta(days=182))]
    if len(pre) >= 3 and len(post) >= 3 and len(win) > 10:
        slope = np.polyfit(range(len(pre)), pre.values, 1)[0]; at = pre.iloc[-1]
        rows.append({'질병': DIS[r.disease], '게시일': t.date(), '제목': r.title, '다룬 정보 범주(제목 기준)': r.categories, '게시 전 4주 평균 관심': round(pre.mean(), 1),
                     '게시 후 4주 평균 관심': round(post.mean(), 1), '변화(지수 포인트)': round(post.mean() - pre.mean(), 1),
                     '게시 전 추세': '상승 중' if slope > 0.5 else ('하락 중' if slope < -0.5 else '보합'),
                     '게시 주 관심(±6개월 최대 대비 %)': round(100 * at / win.max(), 0) if win.max() > 0 else np.nan})
pd.DataFrame(rows).to_csv(PROC / 'table_press_vs_interest.csv', index=False, encoding='utf-8-sig')
press.to_csv(PROC / 'press_titles_classified.csv', index=False, encoding='utf-8-sig')
catrows = []
for k in DIS:
    p = press[press.disease == k]
    for c in list(PURP_KW) + ['기타']:
        catrows.append({'질병': DIS[k], '범주': c, '보도자료 수': int(p.categories.str.contains(c, regex=False).sum()), '전체': len(p)})
pd.DataFrame(catrows).to_csv(PROC / 'table_press_categories.csv', index=False, encoding='utf-8-sig')

# 인플루엔자 절기별 타임라인
srows = []
if 'influenza' in trend_w:
    adv = press_all[(press_all.disease == 'influenza') & press_all.title.str.contains('유행주의보 발령')]; gw = trend_w['influenza']
    for y, lab in ((2024, '2024-25'), (2025, '2025-26'), (2026, '2026-27')):
        a0, a1 = pd.Timestamp(f'{y}-09-01'), pd.Timestamp(f'{y + 1}-08-31')
        w = ili[(ili.week_start >= a0) & (ili.week_start <= a1)].set_index('week_start')['ili']; g_ = gw[(gw.index >= a0) & (gw.index <= a1)]
        if len(w) < 8 or len(g_) < 8: continue
        ip, sp = w.idxmax(), g_.idxmax(); ad = adv[(adv.date >= a0) & (adv.date <= a1)]
        row = {'절기': lab, 'ILI 정점 주(시작일)': ip.date(), 'ILI 정점(의사환자 분율)': w.max(), '검색 정점 주(시작일)': sp.date(), '정점 시차(주, +는 검색이 뒤)': int((sp - ip).days / 7), '관측 주 수': len(w)}
        if len(ad):
            d0 = ad.iloc[0].date; wv = w[w.index <= d0]; gv = g_[g_.index <= d0]
            row.update({'유행주의보 발령일': d0.date(), '발령 주 ILI': wv.iloc[-1] if len(wv) else np.nan, '발령 주 검색 관심(절기 최대 대비 %)': round(100 * gv.iloc[-1] / g_.max(), 0) if len(gv) else np.nan})
        srows.append(row)
pd.DataFrame(srows).to_csv(PROC / 'table_influenza_seasons.csv', index=False, encoding='utf-8-sig')

# 질병별 정점 비교(월)
prow = []
for k in DIS:
    d = M[k]; r = {'질병': DIS[k], '발생 정점 월': str(d.occurrence.idxmax()), '발생 정점값': round(float(d.occurrence.max()), 1), '발생 최대/중앙값': round(float(d.occurrence.max() / d.occurrence.median()), 1)}
    if 'search' in d: r['검색 정점 월'] = str(d.search.idxmax())
    r['위키 정점 월'] = str(d.wiki.idxmax()); prow.append(r)
pd.DataFrame(prow).to_csv(PROC / 'table_peaks.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(prow).to_string()); print(pd.DataFrame(lag_rows).to_string())
