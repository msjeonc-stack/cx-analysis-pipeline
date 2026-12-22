"""연구 2 공통: 경로와 통화 단위 표 만들기.
통화 원문은 이 메모리 안에서만 쓰고, 결과 파일에는 집계만 저장한다(라벨링 시트 제외: 사람이 읽을 로컬 파일).
"""
import pathlib, re
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent           # 연구2_상담재분석
PROJ = ROOT.parent                                              # 프로젝트4 폴더
PROC, FIG, REP, LAB = ROOT / 'data_processed', ROOT / 'figures', ROOT / 'report', ROOT / '라벨링'
CALLS_CSV = PROJ / 'CX파이프라인_팀원들이랑' / '전처리' / '라벨링데이터_QA먼저_최종.csv'      # 팀 전처리본(17,642통화)
B1 = PROJ / '파이프라인' / '_unzipped' / '01_pipeline_bundle' / 'DataAnalysis_pipeline_v0' / 'projects' / '01_Project_4'
ASSIGN_PQ = B1 / '00_data' / 'processed' / 'llm_bertopic_kure_full_reassigned.parquet'      # 통화별 토픽 배정(재배정 후)
CODEBOOK_XLSX = B1 / '04_llm' / 'tables' / '코드북_v5_최종.xlsx'                              # 코드북 v5(동결 2026-11-05)
MASKS = ['[이름]', '[기관]', '[MASK]', '[날짜]', '[전화번호]', '[주소]']
MAJOR = {'A': '코로나19 시민 문의', 'B': '감염병 감시 시스템 업무', 'Z': '필수 코드', 'N': '미분류(노이즈)'}


def load_codebook():
    cb = pd.read_excel(CODEBOOK_XLSX, sheet_name='코드북')
    cb['major'] = cb['major'].astype(str).str[0]
    return cb


def load_calls(with_text=True):
    """통화 1건 = 1행. 열: 통화ID, 출처파일, 발화 수, 글자 수, 고객/상담사 발화 수, (고객 text, 상담사 text), v5 코드, 대분류"""
    d = pd.read_csv(CALLS_CSV)
    d['text'] = d['text'].fillna('').astype(str)
    g = d.groupby('통화ID', sort=True)
    c = pd.DataFrame({'출처파일': g['출처파일'].first(), 'n_turn': g.size(), 'n_char': g['text'].apply(lambda s: s.str.len().sum()),
                      'n_cust_turn': g['화자'].apply(lambda s: (s == '고객').sum()), 'n_agent_turn': g['화자'].apply(lambda s: (s == '상담사').sum())})
    c['n_mask'] = g['text'].apply(lambda s: sum(s.str.count(re.escape(m)).sum() for m in MASKS))
    c['has_date_mask'] = g['text'].apply(lambda s: s.str.contains(re.escape('[날짜]')).any())
    if with_text:
        d['순서'] = d.groupby('통화ID').cumcount()
        c['cust_text'] = d[d['화자'] == '고객'].groupby('통화ID')['text'].apply(lambda s: ' '.join(s))
        c['agent_text'] = d[d['화자'] == '상담사'].groupby('통화ID')['text'].apply(lambda s: ' '.join(s))
        c[['cust_text', 'agent_text']] = c[['cust_text', 'agent_text']].fillna('')
    c = c.reset_index()
    # v5 코드: 재배정 후 토픽 -> 코드북 v5 토픽매핑
    p = pd.read_parquet(ASSIGN_PQ)[['통화ID', 'topic_id_reassigned']]
    tm = pd.read_excel(CODEBOOK_XLSX, sheet_name='토픽매핑')[['topic_id', 'v5_code']]
    p['topic_id'] = p['topic_id_reassigned'].apply(lambda x: f'T{int(x):02d}' if x >= 0 else None)
    p = p.merge(tm, on='topic_id', how='left')
    p['v5_code'] = np.where(p['topic_id_reassigned'] < 0, '미분류', p['v5_code'])
    c = c.merge(p[['통화ID', 'topic_id_reassigned', 'v5_code']], on='통화ID', how='left')
    cb = load_codebook(); mj = dict(zip(cb['code_id'], cb['major']))
    c['major'] = c['v5_code'].map(mj).fillna('N')
    c.loc[c['v5_code'] == '미분류', 'major'] = 'N'
    return c
