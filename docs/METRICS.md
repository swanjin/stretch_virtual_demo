# 지표 정의표 (1단계, 2026-12-09 초안)

분석 단위와 공통 규칙

- 분석 대상: 본 투어 8개 정거장. 연습 정거장(Chill Space)은 모든 지표에서 제외.
- 한 정거장의 자료 = 그 정거장으로 가는 걷기 구간의 스몰토크(`phase` walking, arrival) + 도착 후 평가(interest, fatigue 1–7) + 선택(A/B) + 선택 뒤 Q&A(`phase` qa).
- 보고 형식: 연속값은 M, SD, Mdn, 범위. 비율은 n/N. 제외는 사유별 인원.
- "현재" 열: O = 지금 저장되는 자료로 계산 가능, △ = 일부만 가능, X = 로그 보강 필요.
- LLM 라벨이 필요한 지표는 전체의 10%를 사람이 따로 코딩해 일치도(ICC 또는 κ)를 보고.

## RQ1. 선호가 사람 사이, 사람 안에서 다른가. 왜 다른가. 적응이 필요한가

| ID | 지표 | 정의 | 원천 필드 | 현재 |
|---|---|---|---|---|
| R1-1 | 개인별 B 선택 비율 | B 선택 수 / 8 | `stops[].label` | O |
| R1-2 | 선택 유형 | 전부 A / 전부 B / 혼합. 유형별 n/N | `stops[].label` | O |
| R1-3 | 전환 횟수 | 직전 정거장과 선택이 다른 횟수(0–7). 첫 전환 정거장 번호 | `stops[].label` | O |
| R1-4 | 순서별 B 비율 | 정거장 순서 1–8 각각의 B 선택 n/N | `stops[].label`, 순서 | O |
| R1-5 | 사람 간 분산 비율 | 선택 ~ (1 \| 참가자) 로지스틱 혼합모형의 ICC | `stops[].label` | O |
| R1-6 | 사람 안 요인 | 선택 ~ interest + fatigue + 순서 + (1 \| 참가자). interest, fatigue는 개인 평균 중심화 | `ratings[]`, `stops[].label` | O |
| R1-7 | 사람 간 요인 | B 비율과 `guide_preference`(1–7), Big5 5개 점수의 Spearman 상관 | `pre_survey` | O |
| R1-8 | 고정 정책 불일치율 | 항상 A, 항상 B, 개인 최빈값 고정 정책이 실제 선택과 어긋난 정거장 비율 | `stops[].label` | O |
| R1-9 | 선택 이유(주관식) | `persona_prefer`, `persona_switch`, `persona_when` 응답을 이유 범주로 코딩 | `post_survey.answers` | O (코딩 필요) |

R1-8이 "적응이 필요하다"의 직접 근거다. 개인 최빈값 정책도 틀리는 정거장이 있으면 사람별 고정으로는 부족하다는 뜻이다.

## RQ2. 스몰토크로 선택을 예측할 수 있는가

| ID | 지표 | 정의 | 원천 필드 | 현재 |
|---|---|---|---|---|
| R2-1 | 예측 성능 | Majority, Words only(누적 단어 수와 이번 이동 단어 수의 log만 쓰는 기준선), GPT-4o-mini zero-shot, Ours, Ours+의 accuracy, balanced accuracy, macro-F1. 참가자 단위 leave-one-out. 텍스트 입력은 선택 전 스몰토크만(`phase` pretour, walking, arrival). arrival은 이동 영상이 끝난 뒤 로봇의 마지막 말에 대한 방문자 응답이고, 이 응답이 있어야 선택 창이 열리므로 입력에 포함. 선택 뒤의 Q&A는 입력에 넣지 않음. Ours+ = (1−α)·이전 이동 구간 누적 + α·이번 이동 구간, α는 학습 폴드 안에서 선택 | 이동 중 대화, `stops[].label`, `stops[].walk_turns` | O |
| R2-2 | 전환 정거장 성능 | R2-1을 직전 정거장과 선택이 달라진 정거장만으로 계산 | 위와 같음 | O |
| R2-2b | 발화량별 성능 | 이동 중 총 단어 수의 중앙값으로 사람을 둘로 나눠 R2-1을 각각 계산. 말이 적은 사람에게도 예측이 되는지 확인 | 위와 같음 | O |
| R2-3 | 순서별 성능 | 정거장 순서 1–8 각각의 accuracy | 위와 같음 | O |
| R2-4 | 사전 정보만 쓴 기준선 | `guide_preference`와 Big5만으로 예측한 성능. 스몰토크가 더하는 몫을 보여 줌 | `pre_survey` | O |
| R2-5 | 실시간 예측 기록 | 투어 중 시스템이 낸 예측과 실제 선택의 일치 | `stops[].predicted_label` | X (지금은 비어 있음) |

## RQ3. 어떤 대화 신호가 무엇과 연결되는가

| ID | 지표 | 정의 | 연결 대상 | 원천 필드 | 현재 |
|---|---|---|---|---|---|
| R3-1 | 발화당 단어 수 | 걷기 구간 참가자 발화의 단어 수 / 발화 수 | 외향성 (Mairesse 2007) | `conversation[]` | O |
| R3-2 | 참가자 질문 비율 | 참가자 발화 중 질문인 발화 비율. 되묻기(clarification)는 따로 셈 | interest (Huang 2017) | `conversation[]` + LLM 라벨 | O (라벨 필요) |
| R3-3 | 응답 지연 | 로봇 발화 끝 → 참가자 발화 시작(초). 음성 모드만 | fatigue (Templeton 2022) | 로봇 발화 종료 시각, 참가자 발화 시작 시각 | X |
| R3-4 | 로봇 질문 응답률 | 로봇 스몰토크 질문 중 참가자가 내용으로 답한 비율. 질문 수 기준과 사람 수 기준 둘 다 | 참여도, 선택 | `conversation[]` + LLM 라벨 | O (라벨 필요) |
| R3-5 | 걷기 구간 대화량 | 구간별 참가자 발화 수, 단어 수, 추정 발화 시간(단어 수/150 wpm) | fatigue, 순서 | `conversation[]` | O |
| R3-6 | Q&A 지속 | 선택 뒤 참가자 질문 수, Q&A 시간(초) | interest, 선택 | `conversation[]` (`phase` qa), `events[]` | O |
| R3-7 | 이동 중 대화 → Q&A 참여 | 결과 변수: 정거장별 Q&A 내용 질문 수(라벨 없으면 Q&A 발화 수). 예측 변수: 그 정거장으로 가는 이동 구간의 발화(단어 수, 임베딩). 임베딩은 ridge 회귀, 참가자 단위 leave-one-out. 예측값과 관측값의 Spearman rho(순열 검정 p), 개인 평균을 뺀 within-person r | 관여도(행동 지표) | `conversation[]` (`phase` walking, qa) + LLM 라벨 | O (질문 수는 라벨 필요) |
| R3-8 | 신호 × 요인 표 | 이동 구간 신호 3개(발화당 단어 수, 이동 중 단어 수, 이동 중 질문 수) × 요인 3개. 외향성: 사람당 값 하나, Spearman rho(개인 간). 흥미·피로: 개인 평균을 뺀 r(개인 내), 장소 평균까지 뺀 r을 함께 보고 | 외향성, interest, fatigue | `conversation[]` + LLM 라벨, 사전 설문, 도착 평정 | O |
| R3-9 | 장소별 이동 중 단어 수 | 정거장별 평균 단어 수. 장소 순서가 모두 같아 장소 효과와 순서 효과는 분리 불가 | 기술 통계, R3-7·R3-8의 장소 통제 근거 | `conversation[]` | O |
| R3-10 | 도착 시 무응답 | 영상이 끝난 뒤 로봇의 마지막 발화에 참가자가 답하지 않아 10초 대기 후 자동 진행된 정거장 수와 비율(`arrival_timeout`). 무응답 시간(`st_no_reply_s`) = 로봇 마지막 발화 종료 → 자동 진행 시각. 응답 지연(R3-3)과 따로 보고한다: 무응답은 지연 통계에 넣지 않는다 | 참여도, fatigue | `events[]` (`arrival: timeout`), 앱 v57 이후 | O (v57 이후 세션) |

### R3-7 사전 분석 계획 (2026-12-09, 새 데이터 수집 전에 정함)

- 주 검정: 이동 중 단어 수 → 그 정거장 Q&A의 내용 질문 유무(0/1), 개인 내. 로지스틱 혼합 모형(참가자 무선 절편), 장소(=순서) 통제.
- 대쉬보드 표시: 자기 평균보다 말을 많이 한 이동 뒤 / 그 외 정거장의 질문 비율 막대 2개, 각 비율의 95% 구간(사람 단위 재표집), 차이의 순열 검정 p(사람 안에서 정거장 섞기), 장소 평균을 뺀 r.
- 부 분석: 이동 중 질문 수, 자기 개방, 투어 관련 발화 비율, 임베딩 예측. 개인 간 상관은 부 분석.
- 함께 보고: 질문 유무가 정거장마다 달라지는 사람 수.
- 표시 규칙: 결과가 0/1이면 집단 나눈 비율 막대, 연속이면 산점도와 회귀 직선. 같은 관계에 둘을 함께 쓰지 않음.

R3-1–R3-6은 RQ2 모델의 입력 설명(어떤 신호가 예측에 쓰였는지)으로도 쓴다. Q&A는 선택한 페르소나 설명을 들은 뒤의 발화라 RQ2 입력에서 빼고, R3-7의 결과 변수로만 쓴다.

## 기술 통계 (방법·결과 절 보고용)

| ID | 지표 | 정의 | 원천 필드 | 현재 |
|---|---|---|---|---|
| D-1 | 참가자 수와 제외 | 모집 N, 분석 N, 사유별 제외(미완료, 조기 종료, 기술 오류) | 세션 파일 유무, `post_survey.completed`, `ended_early`, `events[]` error | △ (참가자 ID 없음) |
| D-2 | 세션 시간 | 전체 시간, 단계별 시간(사전 설문, 걷기, 평가·선택, Q&A, 사후 설문) | `events[]` screen, `conversation[].t` | O |
| D-3 | 대화량 | 세션당 참가자·로봇 발화 수와 단어 수 | `conversation[]` | O |
| D-4 | 자료 품질 | 화면 이탈 횟수와 시간, 오류 수, 영상 재생 실패 수 | `events[]` page, error, app | O |
| D-5 | 표본 특성 | 나이, 성별, 로봇 경험, 장소 친숙도, Big5 | `pre_survey` | O |
| D-6 | 조작 확인 | 선택한 페르소나별 정거장 체류 시간. 스크립트 길이는 설계값(A 27–52, B 64–110 단어) | `events[]`, `tour_content.json` | O |

## 쓰지 않는 지표

| 논문 지표 | 쓰지 않는 이유 |
|---|---|
| Rapport 척도, boredom, longer working relationship | 우리 설문에 해당 문항이 없음. 이번 수집의 논지(선호 차이와 예측)와 직접 관련이 없어 추가하지 않음 |
| 표정(facial affect) | 카메라를 쓰지 않음 |
| 작별 인사, lingering conversation | 투어가 버튼으로 끝남. 자발적 지속은 R3-6으로 대신 봄 |
| Task duration 비교 | 조건 비교 설계가 아님. D-2로 기술만 함 |

## 2단계(로그 보강)에서 추가할 것

| 필요한 로그 | 쓰는 지표 |
|---|---|
| 로봇 발화 시작·종료 시각 | R3-3, D-2 |
| 참가자 발화 시작 시각(음성), Talk 버튼 누름·뗌, 입력 시작·전송(텍스트) | R3-3 |
| 참가자 ID(P001 형식) 자동 부여, 실명은 별도 보관 | D-1, 전체 |
| 실시간 예측값 저장 | R2-5 |
| 걷기 구간 시작·종료 시각 명시 | D-2, R3-5 |

## 정할 것 (기본값으로 진행)

| 항목 | 기본값 |
|---|---|
| "전환 정거장" 정의 | 직전 정거장과 선택이 다른 정거장 |
| 응답 지연 범위 | 음성 모드만 보고. 텍스트는 입력 시간이 섞여 제외 |
| RQ4(평가) | 이번 수집 자료로는 다루지 않음. Stage 2에서 지표 정의 |
| 초안의 "에너지" 표기 | 시스템 문항에 맞춰 fatigue로 통일 |

## 2단계에서 추가된 로그 (build wctx-v50-timing-log, 2026-12-09)

| 위치 | 내용 |
|---|---|
| `events[]` type `speech`, 음성 | `robot_response_start`, `robot_audio_start`, `robot_audio_end`(cut), `robot_response_done`, `user_talk_start`(cut_robot), `user_talk_end`(held, sent), `user_speech_start`, `user_speech_end`, `user_transcribed` |
| `events[]` type `speech`, 텍스트 | `user_typing_start`, `user_send`(chars, typed_ms), `robot_reply_request`, `robot_reply_received` |
| `events[]` type `walk` | `start`, `video_play`(pos), `video_pause`(pos), `end` |
| `events[]` type `predict` | 정거장별 예측(label, prob_B, cold_start, turns) |
| `stops[]` | `predicted_label`, `predicted`(prob_A, prob_B, confidence, cold_start, model, n_train) |
| 세션 파일 | `participant_id` (P001…). 이름↔ID 표는 `data/participants/registry.json` |

응답 지연(R3-3) = `robot_audio_end` → 다음 `user_talk_start`(Talk 버튼) 또는 `user_speech_start`(열린 마이크).

무응답(R3-10): 참가자가 끝내 발화를 시작하지 않으면 지연 값이 없다. `latency.csv`에는 `censored = 1`, `start_kind = arrival_timeout` 행으로 남고 (`latency_s` = 그때까지 답이 없던 시간, 실제 지연은 그보다 김), `st_latency_n`·`st_latency_median_s`·`st_latency_mean_s`와 분석의 지연 통계에서는 뺀다. 10초는 앱의 대기 시간(`ARRIVAL_WAIT_MS`)이라 무응답 시간의 하한은 이 값에 따라 달라진다.
