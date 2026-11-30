# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## 사전 학습 자료 (본인 진술 기준, 여러 날에 걸침, 날짜 미확인)

구현 작업과 별도로, 아래 자료를 며칠에 걸쳐 나누어 봤습니다.
- 각 자료를 어느 날 봤는지는 기록이 없어 확인 필요입니다.
- 그래서 날짜별 항목으로 나누지 않고 자료별로 적었습니다.

- **3Blue1Brown 신경망 영상 시리즈**
  - 시청한 영상: 신경망 구조, 경사하강법, 역전파
  - 경사하강법은 큰 흐름을 따라갔습니다. loss를 줄이는 방향으로 파라미터를 조금씩 옮긴다는 흐름입니다.
  - 역전파는 세부 계산을 따라가기 어려웠습니다.
  - 역전파 미적분 편(Backpropagation calculus)은 시청 완료로 기록하지 않습니다 (확인 필요).
- **신경망 강의:** 별도로 수강했습니다. 강의명과 수강 날짜는 확인 필요입니다.
- **『밑바닥부터 시작하는 딥러닝 1』 PDF:** 읽었습니다. 읽은 장·쪽수와 독서 날짜는 확인 필요입니다.

## 2026-11-30 - 실제 구현 작업일 (Day 1~3 범위)

Day 1~3 범위를 모두 이 날 진행했습니다. 아래는 과제의 Day 구분에 따라 나눈 기록입니다.

**표기**
- **[직접]** 내가 시도하고 작성·실행한 것
- **[Claude Code]** Claude Code가 작성하거나 실행한 것
- **[ChatGPT]** ChatGPT에 질문한 것

**학습 방식**
1. 전체 학습 흐름(Forward → Loss → Backward → Update)을 먼저 파악했습니다.
2. 함수별 입력·출력·shape과 코드 연결(`train()` → `TwoLayerNet` → 각 레이어)을 살폈습니다.
3. 그 뒤 테스트 결과를 확인했습니다.

**작업 전 상태 [Claude Code]**
- conda가 없어 프로젝트 `.venv`(Python 3.13)로 환경을 준비하고 MNIST를 내려받았습니다.
- `selfcheck --day 1`을 실행하자 13개가 실패했습니다. 원인은 모두 TODO의 `NotImplementedError`였고, 환경 오류는 없었습니다.

---

### Day 1 범위 - Forward, logits, loss

#### 오늘 직접 구현한 것

- [직접] `Affine.forward`: 입력을 `self.x`에 저장하고 `x @ self.W + self.b`를 반환
- [직접] `ReLU.forward`: `x <= 0` 위치를 `self.mask`에 저장하고, 입력을 복사한 배열에서 그 위치를 0으로 만들어 반환
- [Claude Code] `SoftmaxWithLoss.forward`: 내가 작성하지 않음

#### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Affine1: `x (B, 784) @ W1 (784, 128) + b1 (128,) → (B, 128)`
  - ReLU: 입력과 출력 shape가 같음. 예: `(B, 128)`
- 손으로 확인한 계산: 기록 없음 (확인 필요)
- 반드시 성립해야 하는 조건:
  - `x`의 열 수와 `W`의 행 수가 같아야 함(784)
  - ReLU는 입력 배열을 바꾸지 않아야 함(복사본 수정)

#### 막힌 지점과 해결 과정

- 증상: `Affine.forward`에서 가중치 이름 오류. 정확한 오류 메시지는 기록 없음.
- 원인: `__init__`은 가중치를 `self.W`(대문자)로 저장하는데, forward에서 `self.w`(소문자)로 썼음.
- 해결: [직접] `self.W`로 수정.
- 확인:
  - [직접] ReLU forward 테스트 3개 통과 (본인 기록 기준)
  - [Claude Code] 과제 구현 작업 시작 시 Day 1 forward 테스트 7개(Affine forward 4 + ReLU forward 3)를 실행해 모두 통과

#### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| ChatGPT | Affine의 행렬 shape, forward에서 반환할 값, ReLU mask와 입력 복사, NumPy 문법, 오류 메시지 해석 | [직접] ReLU forward 테스트 3개 통과. Affine forward 테스트는 [Claude Code]가 실행해 통과 |

#### 코드 없이 답할 질문 3개

1. Affine.forward가 입력 x를 저장해야 하는 이유는 무엇인가?
2. logits와 확률은 어떻게 다른가?
3. 모든 logits가 같을 때 loss가 ln(10)인 이유는 무엇인가?

---

### Day 2 범위 - Backward와 chain rule

#### 오늘 직접 구현한 것

- 직접 구현한 것 없음.
- [Claude Code] `SoftmaxWithLoss.backward`, `ReLU.backward`, `Affine.backward` 작성

#### 오늘 확인한 shape와 수식

- 입력/출력 shape (코드와 테스트 결과로 확인. 수식을 직접 유도하지는 않음):
  - `dlogits (B, 10)`
  - `dW2 (128, 10)`, `db2 (10,)`
  - `dW1 (784, 128)`, `db1 (128,)`
  - 각 `dx`는 그 층 입력 `x`와 같은 shape
- 손으로 확인한 계산: 기록 없음 (확인 필요)
- 반드시 성립해야 하는 조건:
  - `dW`는 `W`와 같은 shape, `db`는 `b`와 같은 shape
  - ReLU backward는 forward의 mask 위치 gradient를 0으로 만들어야 함

#### 막힌 지점과 해결 과정

- 직접 시도하지 않은 범위라 기록 없음.
- [Claude Code] gradient check가 기본 `atol=1e-8`에서 `0.00e+00`으로 나와 `atol=0`으로 다시 실행했습니다. 결과는 4.82e-08(H=16, x_train[:8], num_checks=6)이었습니다.

#### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| Claude Code | Day 2 TODO 3개 구현 | 직접 검증하지 않음. Claude Code 실행 결과: `selfcheck --day 2` 26 passed, gradient check 통과(최대 상대 오차 4.82e-08, 다른 조건 1.69e-08, 허용 1e-6) |

#### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape는 각각 무엇과 같아야 하는가?
2. ReLU backward에서 gradient가 0이 되는 위치는 어디인가?
3. gradient check는 어떤 두 gradient를 비교하는가?

---

### Day 3 범위 - SGD와 end-to-end 학습

#### 오늘 직접 구현한 것

- 직접 구현한 것 없음.
- [Claude Code] `SGD.update`(`params[key] -= lr * grads[key]`), `train()` TODO 1~4(forward → loss → backward → update 연결) 작성

#### 오늘 확인한 shape와 수식

- 입력/출력 shape: `params`와 `grads`는 같은 key(`W1`, `b1`, `W2`, `b2`)와 같은 shape를 가짐
- 손으로 확인한 계산: 기록 없음 (확인 필요)
- 반드시 성립해야 하는 조건: 파라미터는 제자리(`-=`)에서 갱신해야 레이어와 공유하는 배열도 함께 바뀜

#### 막힌 지점과 해결 과정

- 직접 시도하지 않은 범위라 기록 없음.

#### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| Claude Code | Day 3 TODO 구현과 전체 검증 실행 | 직접 검증하지 않음. Claude Code 실행 결과는 아래 목록 참고 |

**Claude Code 실행 결과 (Day 3)**
- `selfcheck --day 3`: 10 passed
- 전체 `pytest`: 36 passed
- Synthetic Smoke: Adam 5 epochs, loss 1.650 → 0.007
- MNIST baseline(H=128, SGD lr 0.1, 10 epochs):
  - epoch loss 0.4561 → 0.0903
  - test 정확도 97.05%

2026-11-30 재실행에서도 같은 값이 나왔습니다.

#### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유는 무엇인가?
2. Forward, Loss, Backward, Update가 이 순서인 이유는 무엇인가?
3. loss 감소가 일반화 성능까지 보장하지 않는 이유는 무엇인가?
