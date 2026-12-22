"""연구 2 - 4단계 준비: 사람이 축 A·B를 라벨링할 표본 시트(200통화)를 만든다.
- 표본: 코드북 v5 시민 문의 코드(C01~C11) 코드마다 최대 12통화(132), 미분류 40, 기관 업무 28 = 200
- 라벨러에게는 주제·규칙 결과를 숨긴다(원문만). 키 파일은 따로 저장한다.
- 사람이 200통화를 먼저 직접 라벨링하고, 로컬 LLM(06)이 같은 200통화를 따로 라벨링한 뒤, 사람이 두 결과를 비교해 합의 라벨을 만든다(07).
시트에는 통화 원문이 들어 있는 로컬 파일이므로 외부로 보내지 않는다.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 20261108
rng = np.random.default_rng(SEED)
c = load_calls()
rules = pd.read_csv(PROC / 'calls_rule_labels_no_text.csv')
c = c.merge(rules[['통화ID', 'b_primary', 'n_b']], on='통화ID')

def pick(df, n):
    return df.sample(n=min(n, len(df)), random_state=int(rng.integers(1e9)))
parts = []
for code, g in c[c.major == 'A'].groupby('v5_code'): parts.append(pick(g, 12))
parts.append(pick(c[c.major == 'N'], 40))
b = c[c.major == 'B']
per = max(1, 28 // b['v5_code'].nunique())
bs = pd.concat([pick(g, per) for _, g in b.groupby('v5_code')])
if len(bs) < 28: bs = pd.concat([bs, pick(b.drop(bs.index, errors='ignore'), 28 - len(bs))])
parts.append(bs.head(28))
samp = pd.concat(parts).drop_duplicates('통화ID').sample(frac=1, random_state=SEED).reset_index(drop=True)
samp = samp.head(200); samp['번호'] = np.arange(1, len(samp) + 1)

raw = pd.read_csv(CALLS_CSV); raw['text'] = raw['text'].fillna('').astype(str)
raw = raw[raw['통화ID'].isin(samp['통화ID'])]
def call_text(g):
    s = '\n'.join(f"{r.화자}: {r.text}" for r in g.itertuples())
    return s if len(s) < 30000 else s[:30000] + '\n[이하 생략]'
texts = raw.groupby('통화ID').apply(call_text)
samp['원문'] = samp['통화ID'].map(texts)

OPT_TYPE = ['시민 건강 문의', '기관 업무 문의', '불명']
OPT_A = ['코로나19', '독감·인플루엔자', '결핵', '어린이 감염병(홍역·수두·백일해 등)', '성매개 감염병', '모기·진드기 매개 감염병', '그 밖의 감염병', '질병 일반·기타 건강', '해당 없음(업무 문의)']
OPT_B = ['감염·전파', '예방·건강관리', '검사·진단', '치료·의료이용', '일상생활 영향', '정책·제도', '정보 불확실성', '시스템·업무(해당 없음)', '기존 목적에 안 맞음', '불명']
COLS = ['번호', '통화ID', '원문', '문의 유형', '축 A 질병·건강 주제', '축 B 주된 목적', '축 B 함께 나온 목적(쉼표로 나열, 없으면 비움)', '새 목적 제안(기존에 안 맞을 때)', '메모(애매했던 이유)', '라벨러']

def write(df, path):
    wb = Workbook(); ws = wb.active; ws.title = '라벨링'
    ws.append(COLS)
    for r in df.itertuples():
        ws.append([r.번호, r.통화ID, r.원문, None, None, None, None, None, None, None])
    widths = [6, 8, 90, 16, 24, 20, 30, 24, 28, 10]
    for i, w in enumerate(widths): ws.column_dimensions[chr(65 + i)].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True, color='FFFFFF'); cell.fill = PatternFill('solid', fgColor='1F3B44'); cell.alignment = Alignment(wrap_text=True, vertical='center')
    for row in ws.iter_rows(min_row=2):
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
        ws.row_dimensions[row[0].row].height = 190
    ws.freeze_panes = 'D2'
    for col, opts in (('D', OPT_TYPE), ('E', OPT_A), ('F', OPT_B)):
        dv = DataValidation(type='list', formula1='"' + ','.join(opts) + '"', allow_blank=True); ws.add_data_validation(dv); dv.add(f'{col}2:{col}{len(df) + 1}')
    wb.save(path)
write(samp, LAB / '라벨링시트_L1_200통화.xlsx')
key = samp[['번호', '통화ID', 'v5_code', 'major', 'b_primary', 'n_b']].rename(columns={'v5_code': '코드북v5 코드', 'major': '대분류(A시민/B업무/N미분류)', 'b_primary': '규칙의 주된 목적', 'n_b': '규칙이 언급한 목적 수'})
key.to_csv(LAB / '키_라벨러에게는_보여주지_말 것.csv', index=False, encoding='utf-8-sig')
print('표본', len(samp), samp['major'].value_counts().to_dict())
