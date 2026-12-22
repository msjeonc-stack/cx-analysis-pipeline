"""연구 2 - 4단계: 로컬 LLM이 라벨링 시트의 200통화에 축 A·B를 라벨링한다.
- llama.cpp(llama-server)를 이 컴퓨터 안(127.0.0.1)에서만 열고, 통화 원문은 컴퓨터 밖으로 나가지 않는다.
- 모델: Qwen2.5-7B-Instruct (Q4_K_M, GGUF). 온도 0, JSON 형식 강제.
- 입력: 라벨링/라벨링시트_L1_200통화.xlsx 의 원문. 사람 라벨이 이미 적혀 있어도 읽지 않는다(독립 라벨링).
- 출력: 라벨링/LLM라벨_200통화.csv (번호, 통화ID, 라벨, 이유). 이어서 실행 가능(이미 한 번호는 건너뜀).
사용: python 06_llm_label_local.py [--limit N] [--threads T]
"""
import sys, json, time, pathlib, subprocess, urllib.request, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

SERVER = pathlib.Path('llm/llama-server.exe')  # 로컬 설치 경로로 바꿔 쓴다
MODEL = pathlib.Path('llm/Qwen2.5-7B-Instruct-Q4_K_M.gguf')
PORT = 8089
URL = f'http://127.0.0.1:{PORT}'
OUTCSV = LAB / 'LLM라벨_200통화.csv'
LOG = LAB / '_llm_local_log.txt'
OPT_TYPE = ['시민 건강 문의', '기관 업무 문의', '불명']
OPT_A = ['코로나19', '독감·인플루엔자', '결핵', '어린이 감염병(홍역·수두·백일해 등)', '성매개 감염병', '모기·진드기 매개 감염병', '그 밖의 감염병', '질병 일반·기타 건강', '해당 없음(업무 문의)']
B7 = ['감염·전파', '예방·건강관리', '검사·진단', '치료·의료이용', '일상생활 영향', '정책·제도', '정보 불확실성']
OPT_B = B7 + ['시스템·업무(해당 없음)', '기존 목적에 안 맞음', '불명']

SYSTEM = """당신은 질병관리본부 콜센터 상담 통화를 분류하는 라벨러다. 통화 원문(고객/상담사 대화)을 읽고 아래 기준으로 분류해 JSON으로만 답한다.

[문의 유형]
- 시민 건강 문의: 시민이 건강·질병·방역 정보를 묻는 통화
- 기관 업무 문의: 담당자가 시스템 권한, 신고, 등록, 접속, 인증서 등 업무를 처리하는 통화
- 불명: 판단하기 어려움

[축 A 질병·건강 주제] 통화가 다루는 질병. 업무 문의면 '해당 없음(업무 문의)'.

[축 B 문의 목적] 질문자가 알고 싶은 것의 핵심(시민 건강 문의에만 적용, 업무 문의는 '시스템·업무(해당 없음)')
- 감염·전파: 어떻게 옮는가, 접촉했을 때 위험, 확진 현황
- 예방·건강관리: 어떻게 막는가(백신, 마스크, 수칙, 소독)
- 검사·진단: 증상이 있는데 검사 대상인가, 어디서 받는가, 결과
- 치료·의료이용: 치료, 입원, 병원 이용
- 일상생활 영향: 학교·직장·모임·여행 등 일상에 미치는 영향
- 정책·제도: 지원금, 과태료, 거리두기 단계, 입국 규정, 격리 해제 기준
- 정보 불확실성: 소문·뉴스가 맞는지, 어디서 확인할지 모르겠음
주된 목적은 하나만 고르고, 분명히 함께 물은 다른 목적은 '축B_함께'에 넣는다. 억지로 고르지 말고 어려우면 '불명'. 7개 어디에도 안 맞고 반복될 법하면 '기존 목적에 안 맞음'.
'이유'에는 판단 근거를 30자 이내로 쓰되 통화 문장을 그대로 옮기지 않는다."""

SCHEMA = {'type': 'object', 'properties': {
    '문의유형': {'type': 'string', 'enum': OPT_TYPE}, '축A': {'type': 'string', 'enum': OPT_A},
    '축B_주된목적': {'type': 'string', 'enum': OPT_B}, '축B_함께': {'type': 'array', 'items': {'type': 'string', 'enum': B7}, 'maxItems': 3},
    '이유': {'type': 'string', 'maxLength': 60}},
    'required': ['문의유형', '축A', '축B_주된목적', '축B_함께', '이유']}

def log(msg):
    with open(LOG, 'a', encoding='utf-8') as f: f.write(time.strftime('%H:%M:%S ') + msg + '\n')

def ask(text):
    body = {'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': '통화 원문:\n' + text}],
            'temperature': 0, 'max_tokens': 220, 'cache_prompt': True, 'json_schema': SCHEMA}
    req = urllib.request.Request(URL + '/v1/chat/completions', data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read().decode('utf-8'))
    return json.loads(r['choices'][0]['message']['content']), r.get('usage', {})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--threads', type=int, default=10); a = ap.parse_args()
    sheet = pd.read_excel(LAB / '라벨링시트_L1_200통화.xlsx', usecols=['번호', '통화ID', '원문'])
    done = set(pd.read_csv(OUTCSV)['번호']) if OUTCSV.exists() else set()
    todo = sheet[~sheet['번호'].isin(done)]
    if a.limit: todo = todo.head(a.limit)
    print(f'할 일 {len(todo)}건(이미 완료 {len(done)}건)')
    if not len(todo): return
    srv = subprocess.Popen([str(SERVER), '-m', str(MODEL), '--host', '127.0.0.1', '--port', str(PORT), '-c', '6144', '-t', str(a.threads), '--no-webui'],
                           stdout=open(LAB / '_llama_server_out.txt', 'w'), stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                if urllib.request.urlopen(URL + '/health', timeout=3).status == 200: break
            except Exception: time.sleep(2)
        else: raise RuntimeError('서버가 뜨지 않음')
        for r in todo.itertuples():
            t0 = time.time(); txt = str(r.원문)
            txt = txt if len(txt) <= 3500 else txt[:3500] + '\n[이하 생략]'
            try:
                out, usage = ask(txt)
            except Exception as e:
                log(f'번호 {r.번호} 실패: {str(e)[:80]}'); continue
            row = {'번호': r.번호, '통화ID': r.통화ID, '문의 유형': out['문의유형'], '축 A': out['축A'], '축 B 주된 목적': out['축B_주된목적'],
                   '축 B 함께': ', '.join(out['축B_함께']), '이유': out['이유'], '모델': MODEL.name, '초': round(time.time() - t0, 1), '입력토큰': usage.get('prompt_tokens')}
            pd.DataFrame([row]).to_csv(OUTCSV, mode='a', header=not OUTCSV.exists(), index=False, encoding='utf-8-sig')
            log(f"번호 {r.번호} 완료 {row['초']}초 입력토큰 {row['입력토큰']}")
            print(f"번호 {r.번호} 완료 {row['초']}초", flush=True)
    finally:
        srv.terminate()

if __name__ == '__main__':
    main()
