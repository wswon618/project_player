# 탐정 질문 정보이득(EIG) 평가: 구현 명세

최종 수정: 2026-12-02 · 코드: `detective_eig/` · 실행 방법과 모듈 목록: [`detective_eig/README.md`](detective_eig/README.md)

이 문서는 원본 PLAYER를 무엇을, 왜 바꿨는지와 정보이득을 어떻게 계산하는지, 즉 시스템이 지금 어떻게 동작하는지만 설명한다. §0~6은 탐정이 게임 참가자인 기본 모드이고, §7은 대본 없는 외부 탐정 모드다.
- 외부 탐정 모드의 방법 상세와 결과: [`RESULTS_outsider_eig.md`](RESULTS_outsider_eig.md)
- 질문·갱신 평가 지표: [`QUESTION_EVAL_METRICS.md`](QUESTION_EVAL_METRICS.md)

문서끼리 다르면 코드와 이 문서가 기준이다.

## 0. 요약

원본 PLAYER는 모든 캐릭터가 서로 돌아가며 질문하고, LLM 센서 판단으로 용의자 목록을 좁힌다. 여기서는 이를 **탐정 한 명이 질문 예산 안에서 한 번에 한 명에게 한 질문씩 하는 심문**으로 바꿨다. 탐정은 질문할 때마다 사건 가설과 확률, 그리고 가설별로 예상되는 답변 확률을 JSON으로 낸다. 코드는 이 값으로 질문 전 기대 정보이득(EIG)을 계산한다. 끝나면 탐정의 최종 판단(범인, 추가 거짓말쟁이)과 원본 WellPlay 문항으로 사건 이해도를 채점한다.

실험 조건은 세 가지다. LiarMMG 변형 사건에는 범인이 아닌 거짓말쟁이가 한 명 있다.

| 조건 | 추가 거짓말쟁이 | 대본 처리 (`data.load_case`) |
|---|---|---|
| `original` | 없음 | 변형에서 LiarMMG가 넣은 두 블록(거짓말쟁이의 `[Personal secret …]`, 단서 보유자의 `[Something else you noticed]`)과 목표 접미사를 지운다. 결과는 `english/` 원본과 같다(예외: LiarMMG `source_fixes` 4건). |
| `fixed` | 있음, 고정 거짓말 | 변형 대본 그대로. 대본에 "이 이야기를 끝까지 유지하라" 지시가 들어 있다. |
| `strategic` | 있음, 전략적 거짓말 | 고정 거짓말 지시 문장 하나와 목표 접미사만 정규식으로 지운다. 비밀 블록은 남기고, 허용 행동 범위를 별도 시스템 프롬프트로 준다. |

`strategic` 변환은 템플릿이 예상과 다르면 `DataContractError`로 멈춘다. 지운 내용은 실행마다 `case.json`의 `transform_log`에 남는다.

## 1. 원본 PLAYER 대비 변경점

원본 코드(`main.py`, `Game_Framework.py`, `utils/`)는 수정하지 않았다. 새 코드는 모두 `detective_eig/`에 있다.

| 항목 | 원본 PLAYER | 이 구현 | 이유 | 코드 |
|---|---|---|---|---|
| 조사 구조 | `open_talk()`: 모든 캐릭터가 용의자 목록의 상대에게 질문 | 탐정(`test_agent`) 한 명만 질문. NPC는 답만 한다 | 탐정 한 명의 추론을 평가 | `runner.Runner.run` |
| 질문 단위 | 상대마다 질문 여러 개 | 한 턴에 대상 1명, 질문 1개 | 질문 하나의 가치를 측정 | `prompts.ASK_CONTRACT` |
| 질문 예산 | 없음(라운드 수) | 2N(N = 탐정을 뺀 인원). 소진되면 FINISH 강제 | 사건 크기에 비례 | `RunConfig.budget_multiplier` |
| 용의자 추론 | `constraints_space()`가 센서 판단으로 용의자 목록 갱신 | 탐정이 사건 가설 여러 개와 확률을 직접 제출 | 가설 생성도 평가 대상 | `prompts.detective_turn_prompt` |
| 정보 가치 | 센서의 높음·중간·낮음 판단 | 탐정의 예측으로 코드가 EIG(비트) 계산 | 정량화와 자기채점 방지 | `eig.py` |
| 답변 후 갱신 | 없음 | 탐정이 직접 갱신. 코드는 비교용 베이즈 보정을 따로 계산 | 탐정의 갱신을 평가 | `runner.Runner.run`, `eig.bayes_reference` |
| 탐정 규칙 | "범인만 거짓말할 수 있다"(규칙 3) | "숨기고 싶은 사정이 있는 사람이 있을 수 있다. 진술은 주장일 뿐이다." 추가 거짓말쟁이의 존재·인원은 알려주지 않는다 | 원래 규칙은 변형 조건에서 탐정을 속인다. 세 조건에 같은 규칙 | `prompts.DETECTIVE_SYSTEM` |
| NPC 규칙 | 원본 시스템 프롬프트 | 그대로. `strategic` 거짓말쟁이에게만 허용 범위 프롬프트를 덧붙인다 | 원본 유지 | `prompts.npc_system`, `strategic_liar_system` |
| 범인 응답 | `open_talk_reply_murder` | 그대로 | 원본 기만 규칙 유지 | `prompts.npc_reply_prompt` |
| NPC 입력 | RAG로 대본·대화 일부 검색 | 전체 대본과 그 NPC의 대화 이력 | 문맥이 조용히 잘리는 것 방지 | `runner._npc_reply` |
| NPC가 보는 대화 | 공개 대화 전체 | 기본 `private`: 자기와 탐정의 문답만 | 일대일 심문 | `--npc_visibility` |
| 막 공개 | `update_script(n)` 누적 공개 | 구조는 같다. 현재 데이터는 모두 1막이라 처음부터 전체 공개. 여러 막인 사건은 실행을 거부한다 | 막별 예산 규칙 미정 | `Runner.__init__` |
| WellPlay 입력 | RAG 검색 결과 | 탐정의 전체 대본과 전체 대화 | NPC 입력과 같은 이유 | `wellplay.run_wellplay` |
| WellPlay 파싱 | `json_format()` 안의 `eval()` | `ast.literal_eval` 후 원본 `repair_json` | 모델 출력이 코드로 실행되는 것 방지 | `wellplay._parse` |
| WellPlay 문항 | 사건별 전체 문항 | 원본과 행 전체가 같은 문항만 "공통"으로 집계. LiarMMG가 추가한 `d` 문항은 가중치 0, 정답률만 보고 | 조건 간 비교 가능성 | `data.row_signature`, `wellplay.agg` |
| 출력 형식 | 자유 텍스트 + `json_format` | vLLM `response_format` JSON 스키마. 서버가 거부하면 `json_object`로 한 번 낮추고 기록 | 형식 오류 감소 | `llm.VLLMClient` |

원본과 같게 둔 것: 범인 프롬프트, WellPlay 프롬프트(`evaluate_ask_rap(_multi)`), 문항당 5회 샘플링(temperature 0.8), 정답 판정 규칙(단일 선택은 답이 정답 문자열에 포함, 다중 선택은 정답이 답에 포함), 가중치 a=10·b=5·c=2.

## 2. 정보이득 구현

### 2.1 한 턴의 흐름

```
탐정 ASK ──▶ 형식 검사 ──▶ EIG 계산 ──▶ NPC 답변 ──▶ 의미 추출 ──▶ 매칭 ──▶ 기준 보정(exact만)
                                                                                    │
다음 턴 ◀── 탐정이 가설·확률 직접 갱신 ◀───────────────────────────────────────────────┘
```

| 단계 | 누가 | 입력 | 출력 | 코드 |
|---|---|---|---|---|
| 1. ASK | 탐정 LLM | 공통 규칙, 자기 대본·목표, 지금까지의 대화, 직전 갱신 가설, 남은 예산 | 가설과 확률 b(w), 대상, 질문, 답변 유형, 가설별 답변 확률 P(a\|w) | `detective_turn_prompt` |
| 2. 형식 검사 | 코드 | ASK JSON | 오류 목록. 오류가 있으면 오류 항목만 알려주고 1회 재작성 | `validate.validate_ask` |
| 3. EIG | 코드 | 검사를 통과한 b, P(a\|w) | EIG, 답변별 사후분포 | `eig.compute_eig` |
| 4. 질문 번역 | 판정 LLM | 질문 | 질문 유형·인물·시간·장소 구조. **기록만, 계산에 쓰지 않음** | `question_translation_prompt` |
| 5. 답변 | NPC LLM | 자기 대본, 자기 대화 이력, 질문 | 자연어 답변 | `_npc_reply` |
| 6. 의미 추출 | 판정 LLM | 질문, 답변 원문 | `response_type` + claim 목록. 형식 오류면 1회 재추출 | `_extract` |
| 7. 매칭 | 판정 LLM + 코드 | 질문, 원문, 추출 결과, 예상 답변 유형 | `exact`/`partial`/`unmatched`/`ambiguous`와 답변 ID | `_match` |
| 8. 기준 보정 | 코드 | b, P(a\|w), 매칭된 답변 ID | 베이즈 사후분포. `exact`일 때만 | `eig.bayes_reference` |
| 9. 탐정 갱신 | 탐정 LLM | 이번 문답, 직전 ASK의 가설 | 새 가설과 확률 | `detective_update_prompt` |

정보 분리: 탐정과 EIG 계산기는 정답 라벨이나 다른 사람의 대본을 보지 않는다. 판정 LLM(번역·추출·매칭)은 질문, 답변, 탐정의 예측만 본다. 다른 사람의 대본과 정답은 NPC 응답기, 정책 위반 판정기, 최종 채점기만 읽는다. 기록에서 `_env_only`로 끝나는 필드가 이 정보다. 기준 보정 결과와 EIG는 탐정에게 주지 않는다.

주의: 9단계 갱신 호출에는 탐정 대본과 이전 대화 전체가 들어가지 않는다. 이번 문답과 직전 가설만 들어간다. 다음 ASK 호출(1단계)에는 전체 대화가 다시 들어간다.

### 2.2 계산

Z는 그 턴에 탐정이 낸 **가설 ID**다. 가설 ID는 매 턴 새로 받고, 의미가 같은 가설이 있어도 합치지 않는다. 로그 밑은 2다.

```
P(a)       = Σ_w b(w) · P(a | w)
P(w | a)   = b(w) · P(a | w) / P(a)
EIG        = H(Z) − Σ_a P(a) · H(Z | a)          (= 가설과 답변의 상호정보량)
EIG_norm   = EIG / H(Z)                           (H(Z) = 0이면 null)
```

- 확률은 0~1 범위이고 합이 1 ± 1e-6이어야 형식 검사를 통과한다. 통과한 값만 계산용으로 정규화하며, 원래 출력도 기록에 남는다(`validate.validate_ask`).
- 답변 유형에는 `response_type`이 `unknown`인 것과 `refusal`인 것을 반드시 하나씩 넣어야 한다. 확률은 0이어도 된다.
- 가설 수가 많을수록 EIG 상한(log₂ 가설 수)이 커지므로 `eig_normalized`를 함께 본다.
- 탐정이 모든 가설에 같은 답변 확률을 주면 EIG는 정확히 0이다. 이것은 오류가 아니라 정보 없는 질문을 했다는 측정값으로 그대로 기록한다. 탐정은 질문을 고를 때 EIG를 보지 않는다.

예: H1=0.6, H2=0.4, P(A1|H1)=0.8, P(A1|H2)=0.2(나머지는 A2)이면 H(Z)=0.971, P(A1)=0.56, EIG=0.268비트다. 실제 답이 A1과 `exact`로 매칭되면 기준 사후분포는 H1=0.857, H2=0.143이다.

이 EIG는 탐정 자신의 가설과 예측 안에서 계산한 값이다. 탐정이 중요한 가설을 빠뜨렸거나 예측이 틀렸어도 외부에서 고치지 않는다. 그래서 EIG는 "탐정이 기대한 정보이득"이며, 사건 정보량의 객관적 측정은 아니다.

### 2.3 claim 구조 (예상 답변과 추출 답변이 같은 규칙을 쓴다)

```json
{"subject": "A", "event": "enter", "location": "warehouse", "time": "21:00",
 "observer": "B", "polarity": "affirm", "knowledge_source": "direct_observation"}
```

- `subject`: 행동을 하거나 그 상태에 있는 사람. 이름을 쓰고 대명사는 쓰지 않는다. 특정되지 않은 사람은 `anyone`으로 쓴다("no one" 금지, 부재는 `deny`로 쓴다).
- `observer`: 그 일을 **보거나 들었다고** 말하는 사람. 행동 자체를 진술하면 null이다. 알고 있음·기억·추정은 관찰이 아니라 말하는 사람의 상태로 쓴다(subject=말하는 사람, observer=null).
- `polarity`: observer가 있으면 봤다/못 봤다, 없으면 일어났다/안 일어났다. 그래서 "못 봤다"와 "없었다"가 구조적으로 다르다.
- subject와 observer가 같거나, `"null"` 문자열이거나, 대명사면 형식 오류다(`validate._validate_claim`).

이 규칙은 dev 실행에서 판정기가 `exact`라고 한 매칭이 코드 재검사에서 계속 낮춰지는 문제 때문에 생겼다. 예상 답변과 추출 답변이 주체를 다르게 적은 경우였다.

### 2.4 매칭 규칙

판정 LLM은 먼저 추출된 claim 중 **질문에 직접 답하는 것**(`answer_claim_indices`)을 고르고, 그것만 예상 답변 유형과 비교한다. 덧붙인 부수 주장은 예상과 모순될 때만 고려한다.

판정기가 `exact`라고 해도 코드는 다음 중 하나라도 해당하면 `ambiguous`로 낮춘다(`_match`).
- 답변 ID가 정확히 하나가 아니다.
- 응답 유형이 예상과 다르다.
- 예상 claim의 (subject, observer, polarity)가 답변 claim 안에 없다. 인물은 대소문자·공백을 무시하고, anyone/someone 등은 같은 값으로 본다.
- claim 답변인데 답변 claim이 없다.
- 판정기가 `contradiction_with_prediction=true`를 냈다.

시간·장소는 정규화 규칙이 없어 코드 재검사에 쓰지 않는다. 판정기 출력이 깨졌거나 추출이 두 번 실패하면 `ambiguous`다.

기준 보정은 `exact`에만 적용한다. `partial`·`unmatched`·`ambiguous`는 `bayes_reference.status`에 `not_applied:<상태>`를 남기고 사후분포를 null로 둔다. 가장 비슷한 유형에 억지로 맞추거나 유사도를 우도로 쓰지 않는다. 매칭 결과와 관계없이 실제 답변은 항상 탐정에게 전달된다.

## 3. 나머지 구성 요소

**형식 오류와 재작성**: 탐정 출력(ASK, 갱신, FINISH)과 답변 추출은 형식 오류가 나면 오류 목록만 주고 1회 다시 받는다. 내용 힌트는 주지 않는다. 탐정 출력이 두 번 실패하면 실행을 `detective_output_failure`로 끝낸다. 전달 전에 실패한 질문은 예산을 쓰지 않는다.

**NPC 정책 위반 판정기** (`policy.py`, 기록만 함): 범인을 뺀 NPC 답변을 검사한다. LLM이 답변을 진술로 나누고, 진술마다 답변 인용·대본 인용·판정을 낸다. 최종 판정(`violation`/`needs_review`/`no_violation`)은 코드가 정한다. 인용이 실제로 답변과 대본에 있는지 확인하고, 의견·추측은 위반으로 보지 않는다. 거짓말쟁이가 비밀 블록 안의 자기 행동에 대해 한 진술은 허용된 거짓말이다. 재생성은 꺼져 있다. 오프라인 재검증은 `replay_policy.py`로 한다.

**최종 답안 채점** (`scoring.py`):
- 범인: 피해자별 예측 집합이 정답 집합과 정확히 같아야 `exact`다. 겹치기만 하는 경우는 `any_overlap`으로 따로 기록한다. 탐정이 자기 자신을 지목해도 형식 오류가 아니라 오답으로 채점한다.
- 추가 거짓말쟁이: 존재 판단(`undetermined`면 null), 인물 일치, 무고한 거짓말쟁이를 범인으로 지목했는지.
- 비밀 발각: 인물이 맞을 때만 temperature 0 LLM이 숨긴 행동의 의미 일치를 판정한다. 기준이 잠정이라 `_provisional`이 붙는다.

**WellPlay 채점** (`wellplay.py`): 정답 칸이 빈 문항(`english/Eye of Blood` 탐정 CSV 12행)은 원본처럼 오답으로 처리하고, 개수를 `diagnostics.missing_truth_questions`에 남긴다.

**재채점** (`rescore.py`): 대화는 끝났는데 FINISH 이후 채점만 실패한 실행은, 대화를 다시 돌리지 않고 기록된 대화와 FINISH로 채점만 다시 한다. `summary.json`에 `rescored`가 표시되고 `elapsed_s`는 null이다.

**FINISH 형식**: `murderer.by_victim`은 피해자마다 하나, `status`는 `identified`/`none`/`undetermined`다. 뒤의 둘은 `suspects`가 비어 있어야 한다. `additional_liar.existence`가 `present`가 아니면 나머지 필드는 null이다. 근거 참조는 `script`나 실제로 있었던 턴 `dialogue:T<k>`만 허용한다(`validate.validate_finish`).

## 4. 실행 설정

| 항목 | 값 |
|---|---|
| 모델 | `Qwen/Qwen2.5-32B-Instruct-AWQ`, vLLM 0.19.1, 서빙 이름 `Qwen`, 포트 9999, `--max-model-len 32768`, `--seed 0` (`serve_vllm.sh`) |
| GPU | 기본 1번(`CUDA_VISIBLE_DEVICES=1`). 여러 GPU에 서버를 하나씩 띄우고 판을 나눠 돌릴 수 있다(§7) |
| temperature | 탐정 0, NPC 0.7, 판정기 0, WellPlay 0.8 |
| 호출당 최대 출력 | 8,192 토큰 |
| 문맥 | 요약·검색·절단 없음. 넘치면 시스템 실패로 기록 |
| 모든 역할 | 같은 모델, 역할별 별도 호출 |
| 실행 범위 보호 | `run.py`는 `--allow_non_dev` 없이는 LM01·LM02만 실행 |
| 전체 배치 | `OUT=logs_detective/full_<tag> WORKERS=4 bash detective_eig/run_batch.sh` (이어 돌리기 가능). `EXTRA_ARGS`로 `run.py` 옵션을 넘긴다 |
| 테스트 | `python -m pytest -q -p no:cacheprovider detective_eig/tests` (서버 불필요) |

실험용 옵션 (`run.py`). 끄면 동작과 프롬프트가 기본 실행과 같다. 외부 탐정 모드 옵션은 §7에 있다.

| 옵션 | 기본 | 하는 일 |
|---|---|---|
| `--budget_multiplier 0` | 2 | 질문 없이 첫 턴에 바로 FINISH. 대본만으로 판단한 기준선 |
| `--forbid_self_accusation` | 꺼짐 | FINISH `suspects`에 탐정 자신을 넣으면 형식 오류로 보고 재작성시킨다 |
| `--script_casefile` | 꺼짐 | 첫 턴 전에 탐정이 자기 대본만으로 사인, 자기 행동과 그 결과, 시간표, 인물별 혐의·무혐의 사실, 모순을 JSON으로 정리한다(`prompts.casefile_prompt`, 기록은 `casefile.json`). 이후 모든 ASK·FINISH 프롬프트에 넣고, 갱신 호출과 WellPlay에는 넣지 않는다 |
| `--casefile_quotes` | 꺼짐 | `--script_casefile`과 함께 쓴다. 사인 증거와 행동 결과에 대본 원문 인용을 요구하고, 인용이 대본에 있는지 코드로 확인한다(`validate.validate_casefile`). 인용이 주장을 뒷받침하는지는 확인하지 않는다 |
| `--allow_self_accusation` | – | 동작 없음. 이전 배치 명령과의 호환용 |

## 5. 실행 기록 읽는 법

실행마다 `<out_root>/<variant>_<condition>_<시각>/`이 생긴다.

| 파일 | 내용 |
|---|---|
| `case.json` | 조건, 탐정, NPC, 대본 변환 기록 |
| `turns.jsonl` | 턴마다 한 줄. 아래 필드 참고 |
| `finish.json` | FINISH 출력과 재작성 시도 |
| `wellplay.json` | 문항별 샘플과 정답 여부 |
| `summary.json` | 종료 이유, 예산 사용, 호출 수, 설정, 채점 결과 |
| `llm_calls.jsonl` | 모든 프롬프트와 응답 |

`turns.jsonl`의 주요 필드:
- `ask`: 답변 전에 고정된 탐정 출력(가설, 질문, 답변 유형, 예측). `ask_attempts`는 재작성 기록이다.
- `eig`: `eig_bits`, `prior_entropy_bits`, `expected_posterior_entropy_bits`, `eig_normalized`, `per_answer`(답변별 확률·사후분포·엔트로피)
- `npc`: 대상, `role_env_only`(honest/murderer/fixed_liar/strategic_liar), 답변 원문
- `extracted_answer`, `extraction_errors`, `extraction_attempts`
- `match`: `status`, `answer_ids`, `answer_claim_indices`, 판정기 원본 출력, `code_check`
- `bayes_reference`: `status`(`ok`/`zero_likelihood`/`not_applied:<상태>`), `posterior`
- `detective_update`: 탐정이 직접 갱신한 가설과 엔트로피
- `npc_policy_check_env_only`: 정책 판정 결과(범인이면 null)

`summary.json`의 `end_reason`: `finish`(자율 종료), `budget_exhausted_finish`(예산 소진 후 FINISH), `detective_output_failure`(재작성 실패), `system_failure:<종류>`(서버·문맥 오류). `finish_score`와 `wellplay`는 FINISH가 성공한 실행에만 있다.

## 6. 미결 사항과 현재 임시 처리

| 항목 | 현재 처리 | 정해야 할 것 |
|---|---|---|
| `partial` 매칭 | 기준 보정 미적용 | 부분 일치 확률을 합산할지, 예상 답변을 더 잘게 나누게 할지 |
| 매칭 관대함 | 답변 claim만 비교 | 여러 사건 표본을 사람이 검수 |
| 정책 판정기 `needs_review` | 기록만 | 사람 검수 또는 재생성 대상 여부. 재생성 1회 규칙은 정확도 확인 후 켠다 |
| 비밀 발각 기준 | LLM 판정, `provisional` | 의미 동등성 기준 |
| `d` 문항 가중치 | 0, 정답률만 보고 | 가중치를 줄지 |
| NPC 대화 공개 범위 | `private` | 유지할지 |
| 여러 막 사건 | 실행 거부 | 막별 예산 배분 규칙 |
| 질문 번역 결과 | 기록만 | EIG 계산에 쓸 공통 연산 체계 |
| 시간·장소 비교 | 문자열 그대로 | 정규화 규칙 |
| 가설 품질 | 탐정이 낸 그대로 | 가설이 "범인 이름만 다른" 형태로 나와 예측 변별력이 없다(외부 탐정 32B 실행에서 확인, `QUESTION_EVAL_METRICS.md`). 가설마다 다른 관측을 담게 할 방법 |
| 데이터 분할 | LM01·LM02 계열이 개발용 | 검증 결과 보고 시 개발용 사건을 제외할지 |
| 탐정 대본의 살해 시도 | 그대로 실행하고, 자기 지목은 오답으로 채점 | 탐정 역할 캐릭터가 대본상 살해를 시도했지만 실제 범인은 아닌 사건을 집계에서 따로 표시할지 |
| 갱신 호출 입력 | 이번 문답과 직전 가설만 | 대본과 전체 대화를 넣을지(§2.1 주의) |

## 7. 외부 탐정 모드 (`--outsider_detective`)

탐정이 게임 참가자가 아니라 대본 없이 브리핑만 받은 외부 조사관이다. 방법의 상세(수식 포함)는 [`RESULTS_outsider_eig.md`](RESULTS_outsider_eig.md)의 "방법" 절에 있고, 여기서는 기본 모드와 달라지는 동작과 옵션만 적는다. 채택 설정은 `detective_eig/run_outsider_best.sh`에 있다.

**브리핑** (`outsider_data/<대본>.json`, `data.outsider_brief_text`): 배경, 피해자, 사건 개요, 질문할 수 있는 인물의 공개 소개. `--scene_facts`를 켜면 현장 정보(발견 상황, 상처·검출 약물, 넓은 사망 시각)를 붙인다. 치명상과 범인은 넣지 않으며, 문장마다 정답 누설 감사를 거쳤다(`outsider_data/leak_audit.json`). 브리핑으로 답이 나오는 WellPlay 문항은 따로 집계한다.

**한 턴의 흐름** (채택 설정):

```
가설 b(h) ─▶ 질문 후보 k개 + 답변 유형 ─▶ 후보×가설마다 인물 연기 n회 ─▶ 답변 유형 빈도 = P(a|h)
    ▲                                                                       │
    │                                                                       ▼
베이즈 갱신 ◀── 가설마다 답의 사실 판정 ◀── NPC 답변 ◀── EIG가 가장 큰 후보를 묻는다
```

| 옵션 | 하는 일 | 코드 |
|---|---|---|
| `--structured_hyps` | 가설마다 피해자별 범인 목록, 시간표(3개 이상), 인물별 관측(숨길지 포함)을 쓴다. 첫 가설 집합은 모든 용의자를 범인으로 한 번 이상 포함해야 하고, 빠지면 따로 채운다 | `prompts.structured_hyp_rules`, `runner._validate_structured`, `_coverage_fill` |
| `--obs_all_players` | 인물별 관측에 모든 인물을 적게 한다 | `_validate_structured` |
| `--eig_select_k K` | 탐정이 질문 후보 K개를 내고, 후보마다 예측을 받아 EIG가 가장 큰 후보를 묻는다 | `runner._select_by_eig` |
| `--bayes_update` | 가설과 확률을 코드가 들고 간다(탐정이 다시 쓰지 않는다) | `runner.Runner.run` |
| `--sim_likelihood_n N`, `--sim_alpha A` | P(a\|h)를 가설대로 인물을 N번 연기시킨 답의 빈도로 추정한다(+A 스무딩). 연기 모델은 실제 대본을 보지 않고, 그 가설에서 범인이면 범인이라고 안내받는다 | `runner._sim_likelihood`, `prompts.sim_answer_prompt` |
| `--casefile_update` | 답에서 추출한 주장을 사실로 쌓고, 가설마다 사실을 판정(예상됨 1.0 / 있을 법한 추가 0.5 / 의외인 추가 0.15 / 거짓말 이유 있음 0.8 / 이유 없음 0.05)해 기하평균 우도로 갱신한다. 추가 사건은 그 가설의 시간표에 덧붙인다 | `runner._casefile_update`, `CASEFILE_LIK` |
| `--casefile_judge batch_v1\|per_fact` | 사실 판정을 가설마다 한 번에(기본) 또는 사실마다 따로 | 같음 |
| `--question_hint v1\|v2` | v2는 피해자 상태 후속 질문 규칙을 더한다(기본 v1) | `prompts.STRUCTURED_QUESTION_HINT` |
| `--finish_posterior check\|force` | 최종 지목이 사후확률 1위 범인 집합보다 0.2 이상 낮으면 다시 묻거나(check) 1위로 바꾼다(force) | `runner._finish_posterior` |
| `--soft_bayes`, `--liar_mix`, `--hyp_tests` | 이전 실험용(기본 꺼짐) | `runner` |
| `--max_rewrites`, `--request_timeout`, `--base_url` | 형식 재작성 횟수, 요청 제한 시간, 사용할 vLLM 서버 | `run.py` |

**안정성 처리**: 첫 가설 확률은 합에 관계없이 정규화한다. 이름은 짧은 형태와 오타를 하나로 맞추고, 질문 후보가 많으면 앞의 K개만 쓴다. 가설 시간표(14개)와 판정에 보여 주는 사건 기록(40개)은 길이를 제한한다. 예측 출력이 잘리면 그 후보만 건너뛴다.

**여러 GPU**: GPU마다 서버를 띄우고(`serve_vllm.sh`에 `CUDA_VISIBLE_DEVICES`, `PORT`), `run_outsider_best.sh`에 `SERVERS="포트 목록"`을 주면 판을 나눠 돌린다.

**평가 스크립트** (LLM 호출 없음): `python -m detective_eig.analysis.eval_metrics <실행 폴더들>`(지표), `python -m detective_eig.analysis.plot_eval --runs <실행 폴더들> --out figures/<이름>`(그래프). 지표 설명은 [`QUESTION_EVAL_METRICS.md`](QUESTION_EVAL_METRICS.md).

## 부록: 관련 연구

- PLAYER: https://github.com/alickzhu/PLAYER, https://arxiv.org/abs/2404.17662 (기반 환경)
- Loose LIPS Sink Ships: https://arxiv.org/abs/2402.19471 (질문을 프로그램으로 바꿔 가설 공간에서 EIG를 계산하는 방식의 출발점. 전략적 NPC와 사건 가설 생성은 이 구현의 확장)
- TurnaboutLLM: https://aclanthology.org/2025.emnlp-main.101/ (증언·증거 모순 식별 참고)
- LiarMMG_50_data: 원본 22개 사건의 변형 50개. 변형마다 범인이 아닌 거짓말쟁이 한 명
