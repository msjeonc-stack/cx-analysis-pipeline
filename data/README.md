# 데이터 안내

통화 원문, 통화별 배정 결과, 라벨링 시트는 저장소에 넣지 않았다. 저장소에는 집계표만 있다.

| 데이터 | 내용 | 출처 | 저장소 |
|---|---|---|---|
| 민원(콜센터) 질의-응답 데이터, 질병관리본부 분야 | 정제 후 17,642통화, 367,002발화 | [AI Hub 98번](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=98) | 없음. 직접 신청해 내려받는다 |
| 다산콜센터 코로나19 상담 | 1,366통화, 이 중 210건 라벨링 | 공개 데이터. TODO(주소와 이용 조건 확인) | 없음 |
| 가상 민원 문장 | 156건 | 팀이 직접 작성 | 없음 |

## `results/` 집계표
| 파일 | 내용 |
|---|---|
| `validation_summary.csv` | 평가 데이터 4종의 건수와 일치 건수 |
| `composition.csv` | 학습 통화와 다산콜센터 골드셋의 문의 구성 |
| `external_dasan.json`, `external_synthetic156.json` | 처음 보는 데이터 시험 결과(코드별 집계) |
| `table_code_profile.csv` | 코드별 통화 수와 상담 분량 |
| `table_major_profile.csv` | 대분류별 통화 수와 상담 분량 |
| `table_major_by_source.csv` | AI Hub 원래 분류와 새 분류 비교 |

## 해석할 때 주의
- 통화 날짜가 가려져 있다. 내용으로 보아 코로나19 유행기 상담으로 추정한다.
- 질병관리청 1339 상담 데이터인지는 확인되지 않았다.
