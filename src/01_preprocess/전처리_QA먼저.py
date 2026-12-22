"""
민원(콜센터) Training 라벨링데이터 전처리 — 팀 합의 순서 (QA 먼저 삭제)

1. 열 삭제 (QA 포함)
2. 문장번호 기준 쪼개진 통화 합치기 (+ 직접 확인한 C27596+C27597) → 새 일련번호 부여 (원래ID 보존)
3. 불일치 통화 삭제 (3개 기준: 화자≠칸, 텍스트 칸 모두 빔, 2칸 이상 채워짐)
4. 대화 내용이 완전히 같은 중복 통화 삭제
5. 짧은 통화 정리 (직접 확인한 C785, C21048 삭제)
6. 마스킹: 가림 표시를 [이름][기관][지역][주소][날짜][숫자][전화번호][식별번호][URL][이메일], 판단 불가는 [MASK]로 통일
   (문장 안 앞뒤 말로 판단 → 그래도 모르면 앞 발화 2개가 물어본 것으로 판단) + 라벨별 확인 표본 저장
7. 텍스트 정리: 전각 문자 → 반각, 붙은 같은 토큰 합치기, 자모 오타 고침 (기호 반복·괄호·슬래시·ㅎㅎ 등은 뜻 보존을 위해 유지)

입력: 라벨링데이터_합본_220121_231222.csv (UTF-8)
실행: python 전처리_QA먼저.py
"""
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

IN_CSV = "라벨링데이터_합본_220121_231222.csv"
OUT_CSV = "라벨링데이터_QA먼저_최종.csv"
OUT_MAP = "라벨링데이터_QA먼저_통화ID매핑.csv"
OUT_SAMPLE = "라벨링데이터_QA먼저_마스킹_확인표본_v2.csv"  # v1(200행)은 팀 검토 완료본이라 덮어쓰지 않음

# 원본 열 순서 (합본 CSV 기준)
COLS = ["도메인", "카테고리", "대화셋일련번호", "화자", "문장번호", "고객의도", "상담사의도", "QA",
        "고객질문(요청)", "상담사질문(요청)", "고객답변", "상담사답변",
        "개체명", "용어사전", "지식베이스", "출처폴더", "출처파일"]
TEXT_COLS = ["고객질문(요청)", "상담사질문(요청)", "고객답변", "상담사답변"]
SPEAKER_COLS = {"고객": {"고객질문(요청)", "고객답변"}, "상담사": {"상담사질문(요청)", "상담사답변"}}

# ── 6단계 마스킹 규칙
# 원칙: 가려진 부분만 토큰으로 바꾸고 앞뒤 말은 남김 (ㅇㅇ병원 → [기관]병원)
#       띄어쓰기로만 떨어진 가림은 한 덩어리 / 형태가 분명한 것(URL→이메일→전화번호→날짜)부터 처리
LABELS = ["이름", "기관", "지역", "주소", "날짜", "숫자", "전화번호", "식별번호", "URL", "이메일", "MASK"]
M = (r"(?:(?<![ㄱ-ㅣ])ㅇ+"                      # ㅇ (앞이 ㅡ 같은 자모면 오타라 제외)
     r"|(?<![A-Za-z])[O○◯]{2,}(?![A-Za-z])"
     r"|(?<![A-Za-z.])[Xx]{2,}(?![A-Za-z])"
     r"|\*{2,}|@{2,}"
     r"|ㅁ(?:\s?ㅁ)+"                           # ㅁㅁ병원, ㅁ ㅁ입니다 (ㅇㅇ 대신 ㅁ으로 가린 곳)
     r"|(?<![\d,.:])0{2,}(?![\d,:]))")        # 1,000,000이나 09:00 같은 진짜 숫자는 제외
URL = re.compile(r"https?://\S+|www\.[^\s가-힣]+")  # 가려진 주소만 [URL], www.cdc.go.kr 같은 공개 주소는 유지
# ㅇㅇ닷ㅇㅇ, ㅇㅇ닷컴, ㅇㅇ닷씨오엠슬러시ㅇㅇ 처럼 한글로 읽은 주소
_TLD = r"(?:컴|씨오엠|케이알|넷|오알지|오알|지오|에이씨)"
DOT = re.compile(rf"{M}\s?닷\s?(?:{M}|{_TLD})(?:\s?(?:닷|슬러시|슬러쉬|슬래시)\s?(?:{M}|{_TLD}|[가-힣]{{2,4}}(?=\s?(?:슬러|{M}))))*"
                 rf"(?:\s?(?:슬러시|슬러쉬|슬래시)\s?{M})?")
URL_DIGITS = re.compile(r"(?<=\[URL\])(?!이)[일이삼사오육칠팔구공영]{1,4}(?=$|[\s.?!,]|입|이요|맞|접속)")  # [URL]일 → 주소 끝 숫자 "1" ("이"는 조사와 겹쳐서 제외)
URL_JOIN = re.compile(r"\[URL\](?:\s?(?:슬러시|슬러쉬|닷|숫자)?\s?\[URL\])+")
_MAILDOM = r"(?:네이버|지메일|한메일|네이트|핫메일|야후)"  # "다음"은 일반 단어와 겹쳐서 뺌
EMAIL = re.compile(rf"{M}\s?(?:골뱅이|골뱅잉|엣|at|@)\s?(?:{M}|\[URL\]|{_MAILDOM}|[가-힣]{{2,12}}?(?=\s|$|[.?!,]|입니|이요|맞))"
                   rf"(?:\s?(?:닷|점)\s?(?:{M}|{_TLD}))*"
                   rf"|{M}\s?{_MAILDOM}(?:\s?(?:닷|점)\s?{_TLD})?")   # ㅇㅇㅇ네이버 닷컴
_G = r"(?:ㅇ|O|○|0)"
JUMIN_FULL = re.compile(rf"(?<![ㅇO○0]){_G}{{6}}[\s-]?{_G}{{7}}(?![ㅇO○0])")  # 주민번호 13자리 모양
PHONE_SPAN = re.compile(rf"(?<![ㅇO○0]){_G}{{2,4}}\s{_G}{{3,4}}\s{_G}{{4}}(?![ㅇO○0])")
# ㅇㅇㅇㅇ ㅇㅇㅇㅇ: 전화번호일 수도, 요양기관번호일 수도 있어서 앞 발화로 정함 (resolve_by_context)
NUM_44 = re.compile(rf"(?<![ㅇO○0]){_G}{{3,4}}\s{_G}{{4}}(?=\s?(?:번|으로|로|입니다|이에요|이요|요|맞|[.?!,]|$))")
PHONE = re.compile(r"\d{2,4}-\d{3,4}-\d{4}|[O0○ㅇ]{2,4}-[O0○ㅇ]{3,5}(?:-[O0○ㅇ]{4})?|[O0○ㅇ]{2,4}-(?=\s|$|[가-힣])")
PHONE_CTX = re.compile(r"(?<![A-Za-z])(?:[O○◯0]{4}|ㅇㅇㅇㅇ)(?=\s?(?:번|으로|로|에)?\s?(?:연락|전화|문의|신고|상담))"
                       r"|(?<![A-Za-z])[O○◯]{4}(?=\s?콜센터)")
# 가리지 않은 120(다산콜센터): "지역번호+120", "국번포함120", "120,OOOO로" — 120명·120%·120여개는 숫자라 제외
HOTLINE_120 = re.compile(r"(?<![\d,.])120(?![\d%]|[,.]\d|\s?(?:명|여|개|만|원|분|년|일|세|건|병상|퍼센트))")
PHONE_INLINE = re.compile(r"국번|연락|전화|문의|콜센터|혹은|또는|상담|신고|지역\s?번호|선별")
DATE = re.compile(rf"{M}\s?(?:년|월|일)(?:\s?{M}\s?(?:월|일))*")  # ㅇㅇ년 ㅇㅇ월 ㅇㅇ일 → [날짜] 하나
TIME = re.compile(rf"(?<=오전 |오후 |아침 |저녁 ){M}\s?시")
SPAN = re.compile(rf"{M}(?:\s{M})*")

# 뒤에 오는 말 (긴 단어부터 비교: '시스템'이 '시'보다 먼저)
_AFTER = [
    ("지역", "보건지소|보건소|보건의료원|지소|광역시|특별시|특별자치시|특별자치도|시청|구청|군청|도청|"
             "대로|시|구|군|도|동|읍|면|리|역|지역|아파트|번지|로|길|에 있는"),
    ("기관", "시스템|콜센터|센터|기관|의료원|병원|의원|치과|약국|내과|외과|소아과|한의원|이비인후과|피부과|안과|"
             "연구원|지원|대학교|대학|중학교|고등학교|초등학교|학교|어린이집|유치원|회사|마트|호텔|헬스장|청|공단|협회|"
             "교회|요양원|사이트|홈페이지|앱|어플|과|팀|은행|금고|신협|농협|저축"),
    ("숫자", "번|명|개|호|차|살|세|분|시간|건|회|퍼센트|%"),
    ("이름", "님|선생|씨|상담사|상담원|환자|보호자|어머님|아버님|이라고|라고|이었습|였습|에게|한테|께서|"
             "원장|과장|부장|팀장|실장|소장|약사|간호사|접촉자|확진자|아기"),
]
_WORDS = sorted(((w, k) for k, ws in _AFTER for w in ws.split("|")), key=lambda x: -len(x[0]))
AFTER_RE = re.compile(r"\s?(" + "|".join(re.escape(w) for w, _ in _WORDS) + ")")
WORD2LABEL = dict(_WORDS)
# 앞에 몇 글자가 더 붙은 기관명: ㅇㅇ성형외과, ㅇㅇ요양병원, ㅇㅇ재단, ㅇㅇ 가정의학과, ㅇㅇ 복지정책과
ORG_FLEX = re.compile(r"\s?[가-힣]{0,4}?(?:병원|의원|외과|내과|치과|한의원|약국|의료원|클리닉|의학과|청소년과|정책과|관리과|"
                      r"재단|그룹|프라자|빌딩|타워|홈페이지|사이트|시스템|기관|관리실)")
NOT_REGION = re.compile(r"구요|구여")  # ㅇㅇㅇ구요 = "ㅇㅇㅇ이구요"
SIGNOFF = re.compile(r"\s?입니다\.?\s?(?:감사|좋은)")  # "상담원 ㅇㅇㅇ입니다. 감사합니다"
ROAD_BEFORE = re.compile(rf"{M}\s?(?:대로|번길|로|길)\s$")  # ㅇㅇ로 ㅇㅇㅇ = 도로명 뒤 건물번호
# 앞에 오는 말 (뒤에 오는 말로 못 정했을 때)
BEFORE = [
    ("이름", re.compile(r"(상담원|상담사|담당자|저는|제 이름은|성함은|성함이|이름은|이름이|예금주명은|예금주명|예금주는|예금주|학년|학교|과|팀|"
                        r"센터의|청의|님|보건소|보건지소|병원|의원|약국|센터|(?:^|\s)저|"
                        r"(?:보건소|병원|의원|센터|과|팀)(?:에|의))\s$")),
    ("기관", re.compile(r"(소속은|소속이|소속)\s?$")),
    ("날짜", re.compile(r"(생년월일은|생년월일이|생년월일|생일|날짜|일자)\s?$")),
    ("숫자", re.compile(r"(수는|수가|현재|총|기준|약)\s?$")),
]
# 사람·기관을 특정하는 번호. 그냥 "번호"는 대부분 전화번호라 넣지 않음
ID_WORDS = (r"요양\s?기관\s?(?:코드\s?)?번호|요양\s?기관\s?코드|기관\s?(?:코드|번호)|요양\s?번호|주민\s?(?:등록\s?)?번호|외국인\s?등록\s?번호|"
            r"여권\s?번호|환자\s?번호|확진\s?번호|등록\s?번호|신고\s?번호|접수\s?번호|발급\s?번호|관리\s?번호|면허\s?번호|"
            r"인증\s?번호|비밀\s?번호|사업자\s?(?:등록\s?)?번호|회원\s?번호|상품권\s?번호|핀\s?번호|일련\s?번호|아이디|ID|"
            r"(?<![가-힣])코드")
ID_BEFORE = re.compile(rf"(?:{ID_WORDS})[은는이가을를도]?\s?(?:는|은)?\s?[가-힣]{{0,4}}\s?$")


def mask_len(span):
    return len(re.sub(r"\s", "", span))


def classify_mask(s, m):
    before, after = s[:m.start()], s[m.end():]
    n = mask_len(m.group())
    hit = AFTER_RE.match(after)
    flex = ORG_FLEX.match(after)
    if flex and (not hit or len(flex.group()) > len(hit.group())):
        return "기관"
    hit_label = WORD2LABEL[hit.group(1)] if hit else None
    if hit_label == "지역" and NOT_REGION.match(after.lstrip()):
        hit_label = None
    # 번호 단어 바로 뒤 가림 → 식별번호 (뒤에 기관·지역·이름 단어가 붙으면 그쪽이 우선)
    if ID_BEFORE.search(before[-20:]) and hit_label not in ("기관", "지역", "이름"):
        if "주민" in before[-20:] and n == 6 and not re.search(r"뒷|뒤", before[-20:]):
            return "날짜"  # 주민번호 앞자리 6자리 = 생년월일
        return "식별번호"
    if hit_label:
        if hit_label == "숫자" and hit.group(1) == "번" and re.match(r"\s?번\s?길", after):
            return "지역"  # ㅇㅇ로 ㅇㅇ번길 = 도로명 주소 조각
        if hit_label == "숫자" and hit.group(1) == "번":
            # ㅇㅇㅇㅇ번 = 1339 같은 전화번호, 7자리 이상 + 번 = 요양기관번호 같은 식별번호
            if n >= 7:
                return "식별번호"
            if PHONE_INLINE.search(before[-15:] + after[:20]):
                return "전화번호"
            if n in (3, 4):
                return "번호?"  # 앞 발화에 전화·연락처가 나오면 전화번호, 아니면 숫자 (resolve_by_context)
        return hit_label
    if n <= 4 and SIGNOFF.match(after):
        return "이름"
    if re.match(r"\s?자\b", after) and re.search(r"성함|이름", s):  # 성함이 ㅇ자 ㅇ자 ㅇ자
        return "이름"
    if ROAD_BEFORE.search(before):
        return "지역"
    if n <= 12 and re.search(r"(?:성함|이름)(?:은|는|이|이요)?\s?(?:영문으로|한글으로|한글로|영어로)?\s?$", before):
        return "이름"  # "성함은 영문으로 ㅇㅇㅇ ㅇㅇㅇㅇㅇ" (외국인 이름은 길어서 길이 조건 없이)
    for label, p in BEFORE:
        if p.search(before) and not (label == "이름" and n > 4):  # 이름은 2~4글자
            return label
    # 같은 문장 안의 단서
    if n >= 4 and re.search(ID_WORDS, s):
        return "식별번호"
    if re.search(r"주소(?!창)", s):
        return "지역"
    if n <= 4 and re.search(r"성함|이름|성을|성이|성은|한 명 더|한 분 더", s):
        return "이름"
    return f"MASK:{n}"  # 길이는 앞 발화로 정할 때 씀 (resolve_by_context)


# 앞 발화가 물어본 것으로 대답 속 [MASK]를 정함 ("성함이 어떻게 되세요?" → "ㅇㅇㅇ이요")
ASK = [
    ("식별번호", ID_WORDS),
    ("이메일", r"메일"),
    ("날짜", r"생년월일|생일|언제|며칠|몇 월|날짜는|날짜가"),
    ("이름", r"성함|이름|누구|개설자|대표자|원장|예금주"),
    ("전화번호", r"전화\s?번호|연락처|핸드폰\s?번호|휴대폰\s?번호|번호"),
    ("기관", r"기관명|병원명|소속|어느 병원|어디 병원|상호|업체명"),
    ("지역", r"어느 보건소|어디 보건소|관할|주소(?!창)|어디 사|어디 계|어느 지역|지역이"),
]
PHONE_CUE = re.compile(r"전화|연락처|연락|콜센터|문의|국번")
URL_CUE = re.compile(r"닷|슬러시|슬러쉬|주소\s?창")


def asked_labels(q):
    found, taken = [], []
    for label, p in ASK:
        for m in re.finditer(p, q):
            if not any(a <= m.start() < b for a, b in taken):  # "주민번호"를 "번호"로 또 세지 않음
                found.append((m.start(), label))
                taken.append(m.span())
    return [label for _, label in sorted(found)]


def last_asked(q):
    """앞 발화의 마지막 질문 문장 기준 ("…메일로 보내 드릴게요. 성함이 어떻게 되세요?" → 이름)"""
    for sent in reversed(re.split(r"(?<=[.?!])\s+", q)):
        asked = asked_labels(sent)
        if asked:
            return asked
    return []


def fits(label, n):
    # 길이가 안 맞는 라벨은 고르지 않음: 이름 5글자 이하(외국인 이름 포함), 번호·날짜 4자리 이상
    return {"이름": n <= 5, "전화번호": n >= 4, "날짜": n >= 4, "식별번호": n >= 4,
            "지역": n <= 6, "기관": n <= 6}.get(label, True)


def resolve_by_context(masked, prevs, masked_prevs=(), voucher=False):
    """prevs: 앞 발화 원문(가까운 것부터), masked_prevs: 같은 앞 발화의 1차 마스킹 결과,
    voucher: 상품권 이야기가 나오는 통화"""
    ctx = " ".join(prevs)
    if "[번호?]" in masked:
        # 앞 발화에 전화·연락처 같은 말이 있거나, 이미 [전화번호]가 나왔으면 전화번호
        phone = any(PHONE_CUE.search(q) for q in prevs) or any("[전화번호]" in q for q in masked_prevs)
        # 상품권 통화에서 "ㅇㅇㅇㅇ번을 사용해 주세요"는 상품권 번호 (핸드폰 번호 뒷자리 이야기는 전화번호)
        handset = re.search(r"핸드폰|휴대폰|전화|연락처", masked + " " + (prevs[0] if prevs else ""))
        label = "식별번호" if voucher and not handset else "전화번호" if phone else "숫자"
        masked = masked.replace("[번호?]", f"[{label}]")
    if "[번호44?]" in masked:
        # 같은 문장에 번호 이름이 있거나, 앞 발화의 마지막 질문이 식별번호를 물었을 때만 식별번호
        idq = re.search(ID_WORDS, masked) or any("식별번호" in last_asked(q) for q in prevs[:2])
        masked = masked.replace("[번호44?]", "[식별번호]" if idq else "[전화번호]")
    # 주소(URL)를 불러 주는 중이면 남은 가림·날짜·지역도 주소 일부
    asked_now = last_asked(prevs[0]) if prevs else []
    url_talk = any(URL_CUE.search(q) for q in prevs[:2]) and not asked_now  # 바로 앞에서 다른 걸 물었으면 아님
    if (url_talk or "[URL]" in masked) and len(masked) < 60:
        masked = URL_JOIN.sub("[URL]", re.sub(r"\[(?:MASK:\d+|날짜|지역)\]", "[URL]", masked))
    if "[MASK:" not in masked:
        return masked
    asked = []
    for q in prevs:  # 바로 앞 발화 먼저, 없으면 그 앞 발화
        asked = last_asked(q)
        if asked:
            break
    have = set(re.findall(r"\[([^\]:]+)\]", masked))
    todo = [a for a in dict.fromkeys(asked) if a not in have] or asked[-1:]
    mp = " ".join(masked_prevs)

    def pick(m):
        n = int(m.group(1))
        near = masked[max(0, m.start() - 12):m.start()]  # "뒷자리는 ㅇㅇ"처럼 바로 앞 말
        ok = [a for a in todo if fits(a, n)]
        if ok:
            label = "이름" if (n in (2, 3) and "이름" in ok and ok[0] == "기관") else ok[0]  # "기관명과 성함" → 3글자는 이름
            if len(todo) > 1:
                todo.remove(label)
            if label == "식별번호" and n == 6 and "주민" in ctx + masked and not re.search(r"뒷|뒤", near):
                return "[날짜]"  # 주민번호 앞자리
            return f"[{label}]"
        # 묻는 말이 없을 때: 상담사가 앞에 나온 이름·생년월일을 되묻는 경우
        if n == 6 and ("[이름]" in masked + mp or "[날짜]" in mp or re.search(r"생년월일|생일|주민", ctx)):
            return "[날짜]"
        if n <= 4 and "[이름]" in mp and len(masked) < 25:
            return "[이름]"
        return "[MASK]"

    return re.sub(r"\[MASK:(\d+)\]", pick, masked)


def mask_text(s):
    s = URL.sub(lambda m: "[URL]" if re.search(r"[xX]{3,}|[Oo]{3,}|ㅇ", m.group()) else m.group(), s)
    s = DOT.sub("[URL]", s)
    s = HOTLINE_120.sub("[전화번호]", s)
    s = URL_DIGITS.sub("", s)
    s = EMAIL.sub("[이메일]", s)
    s = JUMIN_FULL.sub("[식별번호]", s)
    s = PHONE_SPAN.sub("[전화번호]", s)
    s = NUM_44.sub("[번호44?]", s)
    s = PHONE.sub("[전화번호]", s)
    s = PHONE_CTX.sub("[전화번호]", s)
    s = DATE.sub("[날짜]", s)
    s = TIME.sub("[날짜]", s)
    return SPAN.sub(lambda m: f"[{classify_mask(s, m)}]", s)


# ── 주소: 도로명·지번 주소는 URL·이메일처럼 전체를 [주소] 하나로 (마스킹 마지막 단계)
_SLOT = r"\[(?:지역|숫자|MASK)\]"
_ADMIN_SUFFIX = r"(?:특별자치시|특별자치도|특별시|광역시|남도|북도|도|시|군|구|읍|면|동|리)"
_NOT_ADMIN = (r"(?!(?:다시|정도|연구|전면|화면|측면|반면|방면|이면|라면|하면|되면|보면|그러면|아니면|가면|오면|제도|속도|각도|"
              r"시도|지도|어디|한도|용도|태도|온도|습도|빈도|보도|역시|혹시|당시|동시|즉시|임시|수시|잠시|별도|여기|거기|저기|"
              r"표시|게시|제시|지시|개시|무시|실시|일시|전시)(?![가-힣]))")
_NEXT_COMP = rf"(?=\s?,?\s?(?:{_SLOT}|[가-힣]{{1,6}}?(?:{_ADMIN_SUFFIX}|대로|로|길)(?![가-힣])))"
# 가리지 않은 행정구역 이름(팔달구, 남면, 경상남도)은 짧고, 바로 뒤에 다른 주소 조각이 이어질 때만
_ADMIN = (rf"(?:{_SLOT}{_ADMIN_SUFFIX}"
          rf"|(?<![가-힣]){_NOT_ADMIN}[가-힣]{{1,3}}?(?:특별자치시|특별자치도|특별시|광역시|남도|북도|도|시|군|구|읍|"
          rf"(?<![하되으라이다보가오러니들려르만])면|동|리)(?![가-힣]){_NEXT_COMP}"
          rf"|(?<![가-힣])(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)(?![가-힣])"
          rf"{_NEXT_COMP})(?![가-힣])")  # 시도 약칭: 경기 부천시 ㅇㅇ동
_NOT_ROAD = (r"(?!(?:숫자|대문자|소문자|한글|영어|영문|지원비|비용|금액|전화|문자|메일|이쪽|그쪽|저쪽|보건소|병원|센터|"
             r"우편|팩스|카톡|문의|번호|직접|따로|별도|새로|바로|주로)로)")
_ROAD = (rf"(?:{_SLOT}|(?<![가-힣\d]){_NOT_ROAD}[가-힣]{{1,6}}?(?<!으))"
         r"\s?(?:대로|번길|로|길)(?![가-힣])")
_NUM = (rf"(?:{_SLOT}|\d+)(?:\s?(?:-|다시|의)\s?(?:{_SLOT}|\d+))*"
        r"(?:\s?번\s?길|번지|호|층|동|번)?(?!\s?(?:보건|시청|구청|군청|병원|의원|센터|약국))")
_COMP = rf"(?:{_ROAD}|{_ADMIN}|{_NUM})"
ADDR_RUN = re.compile(rf"{_COMP}(?:\s?,?\s?{_COMP})*")
_ROAD_RE, _ADMIN_RE = re.compile(_ROAD), re.compile(_ADMIN)


def make_address(s):
    if "[" not in s:
        return s

    def repl(m):
        run = m.group()
        comps = re.findall(_COMP, run)
        if "[" not in run or len(comps) < 2:
            return run
        road = _ROAD_RE.search(run)
        lot = re.search(rf"{_SLOT}\s?(?:번지|호|층)|{_SLOT}\s?(?:-|다시)\s?{_SLOT}", run)
        # 도로명·지번이 있거나, "주소" 이야기 중에 행정구역이 2개 이상 이어지면 주소
        addr_talk = re.search(r"주소|도로명|지번", s) and len(_ADMIN_RE.findall(run)) >= 2
        if road and not re.search(_SLOT, road.group()):
            # 가리지 않은 '○○로'(배재로)는 뒤에 가린 번호가 있고, 행정구역과 같이 나오거나 주소 이야기 중일 때만
            # ("지원비로 [MASK]원", "대문자로 [MASK]"는 주소 아님)
            if not (re.search(_SLOT, run[road.end():])
                    and (_ADMIN_RE.search(run) or re.search(r"주소|도로명|번지|번\s?길", s))):
                road = None
        if not (road or lot) and re.match(r"\s?(?:보건|시청|구청|군청|도청|병원|의원|센터|약국)", s[m.end():]):
            return run  # "[지역]시 [지역]구 보건소"는 보건소 이름
        return "[주소]" if (road or lot or addr_talk) else run

    s = ADDR_RUN.sub(repl, s)
    if "[주소]" in s:  # "ㅇㅇㅇ길이 아니라 ㅇㅇ길 ㅇㅇ" → 앞의 도로명도 주소
        s = re.sub(r"\[지역\]\s?(?:대로|번길|로|길)(?=이|은|는|을|를|에|도|\s|$|[.,?!])", "[주소]", s)
    return s


def log(step, df):
    print(f"[{step}] 통화 {df['통화ID'].nunique() if '통화ID' in df else df['대화셋일련번호'].nunique():,} / 행 {len(df):,}")


df = pd.read_csv(IN_CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
df.columns = COLS
df["문장번호"] = df["문장번호"].astype(int)
log("0 합본", df)

# ── 1. 열 삭제 (QA 포함). 출처파일은 통화 합치기 조건에 필요해서 남김
df = df[["출처파일", "대화셋일련번호", "문장번호", "화자"] + TEXT_COLS].copy()
print("[1 열 삭제] 남은 열:", df.columns.tolist())

# ── 2. 쪼개진 통화 합치기
# 조건: 같은 출처파일 + 바로 이웃한 ID(접두어 같고 번호 +1) + 뒤 통화 첫 문장번호 = 앞 통화 마지막 문장번호 + 1
m = df["대화셋일련번호"].str.extract(r"^([A-Za-z]+)(\d+)$")
df["_pre"], df["_num"] = m[0], m[1].astype(int)

conv = (df.groupby(["출처파일", "대화셋일련번호"], sort=False)
          .agg(pre=("_pre", "first"), num=("_num", "first"),
               first=("문장번호", "min"), last=("문장번호", "max"))
          .reset_index())
key = {(r.출처파일, r.pre, r.num): r for r in conv.itertuples()}

group_of = {}  # (출처파일, 원래ID) -> 묶음 대표 원래ID
for r in sorted(conv.itertuples(), key=lambda r: (r.출처파일, r.pre, r.num)):
    prev = key.get((r.출처파일, r.pre, r.num - 1))
    if r.first != 1 and prev is not None and r.first == prev.last + 1:
        group_of[(r.출처파일, r.대화셋일련번호)] = group_of[(prev.출처파일, prev.대화셋일련번호)]
    else:
        group_of[(r.출처파일, r.대화셋일련번호)] = r.대화셋일련번호

# 직접 확인해서 합친 통화: 뒤 통화의 문장번호가 1부터 다시 시작해 자동으로 못 찾은 경우
# C27596의 질문에 C27597의 답이 바로 이어짐
MANUAL_MERGE = [("기타문의", "C27596", "C27597")]
for f, front, back in MANUAL_MERGE:
    last = df.loc[(df["출처파일"] == f) & (df["대화셋일련번호"] == front), "문장번호"].max()
    df.loc[(df["출처파일"] == f) & (df["대화셋일련번호"] == back), "문장번호"] += last
    group_of[(f, back)] = group_of[(f, front)]

df["_group"] = [group_of[(f, c)] for f, c in zip(df["출처파일"], df["대화셋일련번호"])]
merged = df.groupby(["출처파일", "_group"])["대화셋일련번호"].nunique()
merged = merged[merged > 1]
print(f"[2 통화 합치기] {len(merged)}묶음, 조각 {merged.sum()}개 → {len(merged)}통화")

# 새 일련번호: 출처파일 → 접두어 → 번호 순으로 1부터
order = (df.groupby(["출처파일", "_group"], sort=False)
           .agg(_pre=("_pre", "first"), _num=("_num", "min")).reset_index()
           .sort_values(["출처파일", "_pre", "_num"]).reset_index(drop=True))
order["통화ID"] = range(1, len(order) + 1)
df = df.merge(order[["출처파일", "_group", "통화ID"]], on=["출처파일", "_group"])
ids = (df.groupby("통화ID")["대화셋일련번호"]
         .apply(lambda s: "+".join(pd.unique(s))).rename("원래ID"))
df = df.merge(ids, left_on="통화ID", right_index=True)
df = df.sort_values(["통화ID", "문장번호"]).reset_index(drop=True)
log("2 통화 합치기 + 새 일련번호", df)

# ── 3. 불일치 통화 삭제 (공백만 있는 칸은 빈 칸으로 봄)
filled = pd.DataFrame({c: df[c].str.strip() != "" for c in TEXT_COLS})
n_filled = filled.sum(axis=1)
filled_col = filled.idxmax(axis=1)
speaker_bad = (n_filled == 1) & ~pd.Series(
    [c in SPEAKER_COLS.get(s, set()) for s, c in zip(df["화자"], filled_col)], index=df.index)
bad = pd.DataFrame({"화자≠칸": speaker_bad, "모두 빔": n_filled == 0, "2칸 이상": n_filled >= 2})
for c in bad:
    print(f"  {c}: {bad[c].sum():,}행 / {df.loc[bad[c], '통화ID'].nunique():,}통화")
bad_calls = set(df.loc[bad.any(axis=1), "통화ID"])
df = df[~df["통화ID"].isin(bad_calls)].copy()
print(f"[3 불일치 삭제] {len(bad_calls):,}통화 삭제")
log("3 불일치 삭제", df)

# 텍스트 4칸 → text 1칸 (이제 행마다 정확히 1칸만 채워져 있음)
df["text"] = df[TEXT_COLS].apply(lambda r: next(v for v in r if v.strip()), axis=1)
df["text"] = df["text"].map(lambda s: re.sub(r"\s+", " ", s).strip())

# ── 4. 중복 통화 삭제: 화자+text 순서가 완전히 같으면 통화ID가 가장 작은 것만 남김
seq = df.groupby("통화ID").apply(lambda g: "\n".join(g["화자"] + ":" + g["text"]))
dup_calls = set(seq[seq.duplicated(keep="first")].index)
df = df[~df["통화ID"].isin(dup_calls)].copy()
print(f"[4 중복 삭제] {len(dup_calls):,}통화 삭제")
log("4 중복 삭제", df)

# ── 검증: 통화 안 문장번호가 1부터 끊김 없이 이어지는지
chk = df.groupby("통화ID")["문장번호"].agg(lambda s: list(s) == list(range(1, len(s) + 1)))
print(f"[검증] 문장번호 1부터 연속 아닌 통화: {(~chk).sum()}개")

# ── 5. 짧은 통화 정리: 직접 확인해서 이어지는 통화가 없는 1줄 통화만 삭제
# C785, C21048은 한 줄뿐인 통화. C34875(3줄)는 정상 짧은 대화라 유지
DROP_SHORT = ["C785", "C21048"]
df = df[~df["원래ID"].isin(DROP_SHORT)].copy()
print(f"[5 짧은 통화 삭제] {DROP_SHORT}")
log("5 짧은 통화 삭제", df)

# 남은 짧은 통화 / 한쪽 화자 통화 (확인용 출력만)
stat = df.groupby("통화ID").agg(원래ID=("원래ID", "first"), 행수=("text", "size"), 화자종류=("화자", "nunique"))
print("[5 남은 짧은 통화]", stat[(stat["행수"] <= 3) | (stat["화자종류"] < 2)]["원래ID"].tolist())

# ── 6. 마스킹: 원본의 가림 표시(ㅇㅇ, OO, xxx, **, @@, 00)를 라벨 토큰으로 통일
df["원문"] = df["text"]
df["text"] = df["text"].map(mask_text)
# 대답 속 [MASK]는 같은 통화의 앞 발화 2개(원문)가 무엇을 물었는지로 다시 판단
g = df.groupby("통화ID")
prevs = [g["원문"].shift(i).fillna("") for i in (1, 2, 3)]
mprev = [g["text"].shift(i).fillna("") for i in (1, 2, 3)]
voucher = df["통화ID"].isin(df.loc[df["원문"].str.contains(r"상품권|핀\s?번호"), "통화ID"])
df["text"] = [resolve_by_context(t, (p1, p2, p3), mp, v)
              for t, p1, p2, p3, v, *mp in zip(df["text"], *prevs, voucher, *mprev)]
df["text"] = df["text"].map(make_address)  # 도로명·지번 주소는 전체를 [주소] 하나로


def account_number(masked, p1, p2):
    """계좌번호 이야기 중이면 전화번호 모양의 번호도 [식별번호] ("계좌번호 좀 알 수 있어요?" → "[MASK] 금고 [전화번호]")"""
    if not re.search(r"\[(?:전화번호|MASK)\]", masked) or not re.search(r"계좌", masked + p1 + p2):
        return masked
    plain = re.sub(r"\[[^\]]+\]", "", masked)  # [전화번호] 토큰 글자는 빼고 판단
    if re.search(r"핸드폰|휴대폰|연락처|전화\s?번호", plain + " " + p1):  # 같은 자리에서 전화번호도 물었으면 손대지 않음
        return masked
    masked = masked.replace("[전화번호]", "[식별번호]")
    return re.sub(r"\[식별번호\](?:\s?\[(?:MASK|숫자|식별번호)\])+", "[식별번호]", masked)  # 끊어 읽은 계좌번호는 하나로


df["text"] = [account_number(t, a, b) for t, a, b in zip(df["text"], prevs[0], prevs[1])]
for k in LABELS:
    n = df["text"].str.count(re.escape(f"[{k}]")).sum()
    print(f"  [{k}] {n:,}개")
left = df["text"].str.contains(r"ㅇㅇ|OO|○○|\*\*|@@").sum()
print(f"[6 마스킹] 바뀐 행 {(df['text'] != df['원문']).sum():,} / 가림 표시가 남은 행 {left}")

# ── 7. 텍스트 정리 (뜻이 바뀌지 않는 최소한만)
# 전각 → 반각: "내요？"와 "내요?"가 다른 글자로 세어지지 않게 (．？，０ 등 U+FF01~FF5E, 전각 공백)
before7 = df["text"].copy()
FULLWIDTH = {c: chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)} | {0x3000: " "}
df["text"] = df["text"].str.translate(FULLWIDTH)
n_fw = (df["text"] != before7).sum()
# 같은 토큰이 붙어 나오면 하나로: [숫자][숫자]명 → [숫자]명 (마스킹이 만든 흔적)
TOKEN_RUN = re.compile(r"(\[(?:" + "|".join(LABELS) + r")\])(?:\s?\1)+")
mid = df["text"].copy()
df["text"] = df["text"].str.replace(TOKEN_RUN, r"\1", regex=True)
n_tok = (df["text"] != mid).sum()
# 자모 오타 고침 (자모_확인목록.csv에서 확인한 33행). ㅎㅎ·ㅋㅋ·ㅠㅠ 같은 감정 표현은 그대로 둠
TYPO_FIX = [("아ㅛ>", "요?"), ("아ㅛ", "요"), ("에ㅛ", "에요"), ("네ㅛ", "네요"), ("바랍니ㅣ다", "바랍니다"),
            ("수 ㅣ있습니다", "수 있습니다"), ("습니다ㅏ", "습니다"), ("습니다ㅣ", "습니다"), ("입닏.ㅏ", "입니다."),
            ("ㄴ디ㅏ", "니다"), ("습ㄴ다", "습니다"), ("어ㄸ?ㄴ점", "어떤 점"), ("어ㄸ?ㅎ게", "어떻게"),
            ("ㄸ?ㄹ어죠", "떨어져"), ("하기ㄸ래문에", "하기 때문에"), ("ㄱ럼", "그럼"), ("검ㅅ마", "검사"),
            ("도대ㅔ", "도대체"), ("될ㄲㆍ요", "될까요"), ("영향응ㄹ", "영향을"), ("특성드ㅡㅇ", "특성 등"),
            ("띄게 ㅏ오염된", "띄게 오염된")]
mid = df["text"].copy()
for a, b in TYPO_FIX:
    df["text"] = df["text"].str.replace(a, b, regex=False)
n_typo = (df["text"] != mid).sum()
print(f"[7 텍스트 정리] 전각→반각 {n_fw}행 / 붙은 같은 토큰 합치기 {n_tok}행 / 자모 오타 {n_typo}행")

# 라벨별 확인 표본 (원문/마스킹 비교, 판정 칸은 직접 채움)
SAMPLE_N = {"이름": 30, "기관": 30, "지역": 30, "MASK": 30, "날짜": 20, "숫자": 20, "전화번호": 20, "식별번호": 20,
            "URL": 10, "이메일": 10}
picked, parts = set(), []
for k, n in SAMPLE_N.items():
    pool = df[df["text"].str.contains(re.escape(f"[{k}]")) & ~df.index.isin(picked)]
    s = pool.sample(min(n, len(pool)), random_state=42)
    picked.update(s.index)
    parts.append(s.assign(확인라벨=k))
sample = pd.concat(parts)[["확인라벨", "통화ID", "원래ID", "문장번호", "화자", "원문", "text"]]
sample = sample.rename(columns={"text": "마스킹후"}).assign(판정="", 맞는라벨="", 메모="")
print(f"[6 확인 표본] {len(sample)}행")

# ── 저장
out = df[["통화ID", "원래ID", "출처파일", "문장번호", "화자", "text"]]
out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
df.drop_duplicates("통화ID")[["통화ID", "원래ID", "출처파일"]].to_csv(OUT_MAP, index=False, encoding="utf-8-sig")
sample.to_csv(OUT_SAMPLE, index=False, encoding="utf-8-sig")
print("저장:", OUT_CSV, OUT_MAP, OUT_SAMPLE)
