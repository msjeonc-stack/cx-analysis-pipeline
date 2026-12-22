"""연구 2 - 4단계: 사람 라벨과 로컬 LLM 라벨을 나란히 놓은 합의 시트를 만든다.
전제: 사람이 라벨링시트_L1을 먼저, LLM의 영향 없이 모두 채웠고, 06으로 LLM 라벨(LLM라벨_200통화.csv)이 만들어져 있다.
시트에는 통화 원문이 있는 로컬 파일이다. 사람과 LLM이 다른 통화가 위에 오도록 정렬하고, '합의' 열은 비워 둔다.
사용: python 07_make_consensus_sheet.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OPT_TYPE = ['시민 건강 문의', '기관 업무 문의', '불명']
OPT_A = ['코로나19', '독감·인플루엔자', '결핵', '어린이 감염병(홍역·수두·백일해 등)', '성매개 감염병', '모기·진드기 매개 감염병', '그 밖의 감염병', '질병 일반·기타 건강', '해당 없음(업무 문의)']
OPT_B = ['감염·전파', '예방·건강관리', '검사·진단', '치료·의료이용', '일상생활 영향', '정책·제도', '정보 불확실성', '시스템·업무(해당 없음)', '기존 목적에 안 맞음', '불명']

h = pd.read_excel(LAB / '라벨링시트_L1_200통화.xlsx')
n_empty = int(h[['문의 유형', '축 B 주된 목적']].isna().any(axis=1).sum())
if n_empty:
    sys.exit(f'사람 라벨이 비어 있는 통화가 {n_empty}건 있다. 모두 채운 뒤 다시 실행한다(LLM 결과는 사람 라벨링이 끝난 뒤에 본다).')
L = pd.read_csv(LAB / 'LLM라벨_200통화.csv')
h = h.rename(columns={'문의 유형': 'H_유형', '축 A 질병·건강 주제': 'H_축A', '축 B 주된 목적': 'H_B', '축 B 함께 나온 목적(쉼표로 나열, 없으면 비움)': 'H_함께'})
L = L.rename(columns={'문의 유형': 'L_유형', '축 A': 'L_축A', '축 B 주된 목적': 'L_B', '축 B 함께': 'L_함께', '이유': 'L_이유'})
d = h[['번호', '통화ID', '원문', 'H_유형', 'H_축A', 'H_B', 'H_함께']].merge(L[['번호', 'L_유형', 'L_축A', 'L_B', 'L_함께', 'L_이유']], on='번호', how='left')
d['유형 일치'] = np.where(d.H_유형 == d.L_유형, '같음', '다름'); d['B 일치'] = np.where(d.H_B == d.L_B, '같음', '다름')
d['다른 항목 수'] = (d['유형 일치'] == '다름').astype(int) + (d['B 일치'] == '다름').astype(int)
d = d.sort_values(['다른 항목 수', '번호'], ascending=[False, True]).reset_index(drop=True)
print(f"사람과 LLM이 다른 통화: 문의 유형 {int((d['유형 일치'] == '다름').sum())}건, 축 B 주된 목적 {int((d['B 일치'] == '다름').sum())}건 / {len(d)}건")

COLS = ['번호', '통화ID', '원문', '사람: 문의 유형', '사람: 축 A', '사람: 축 B 주된', '사람: 함께', 'LLM: 문의 유형', 'LLM: 축 A', 'LLM: 축 B 주된', 'LLM: 함께', 'LLM: 이유', '유형 일치', 'B 일치',
        '합의 문의 유형', '합의 축 A', '합의 축 B 주된 목적', '합의 축 B 함께 나온 목적', '합의 메모(어느 쪽을 왜 따랐는지)']
wb = Workbook(); ws = wb.active; ws.title = '합의'; ws.append(COLS)
for r in d.itertuples():
    ws.append([r.번호, r.통화ID, r.원문, r.H_유형, r.H_축A, r.H_B, r.H_함께, r.L_유형, r.L_축A, r.L_B, r.L_함께, r.L_이유, r._13, r._14, None, None, None, None, None])
widths = [6, 8, 80, 14, 18, 16, 20, 14, 18, 16, 20, 26, 8, 8, 16, 18, 18, 24, 30]
for i, w in enumerate(widths): ws.column_dimensions[chr(65 + i)].width = w
for cell in ws[1]:
    cell.font = Font(bold=True, color='FFFFFF'); cell.alignment = Alignment(wrap_text=True, vertical='center')
    cell.fill = PatternFill('solid', fgColor='0E8C86' if cell.value.startswith('합의') else ('EE6352' if cell.value.startswith('LLM') else '1F3B44'))
for row in ws.iter_rows(min_row=2):
    for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[row[0].row].height = 170
    if row[12].value == '다름' or row[13].value == '다름':
        for c_ in (row[12], row[13]): c_.fill = PatternFill('solid', fgColor='FDE2DF')
ws.freeze_panes = 'D2'
for col, opts in (('O', OPT_TYPE), ('P', OPT_A), ('Q', OPT_B)):
    dv = DataValidation(type='list', formula1='"' + ','.join(opts) + '"', allow_blank=True); ws.add_data_validation(dv); dv.add(f'{col}2:{col}{len(d) + 1}')
wb.save(LAB / '합의시트_200통화.xlsx'); print('저장', LAB / '합의시트_200통화.xlsx')
