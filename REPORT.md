# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

> 작성 기준 (2026-11-30): 이 문서의 수치는 모두 실제 실행 로그에서 가져왔습니다. 2026-11-30에 Claude Code가 같은 명령을 다시 실행해 값이 일치하는 것을 확인했습니다. 실행 시간만 예외로, 실행할 때마다 달라집니다.
> 누가 무엇을 작성·실행했는지는 6절에 구분해 적었습니다.
> 학습 흐름 시각화 도구(`visualizer/`)는 과제 구현과 별개로 Claude Code가 만든 보조 자료입니다. 이 문서의 구현·검증 결과에는 포함하지 않았습니다.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  |  |  |

(본인이 직접 기입해야 합니다. 확인할 수 없는 정보라 비워 두었습니다.)

## 1. 전체 학습 흐름

실제 실행한 batch의 shape입니다 (MNIST baseline: B=128, hidden H=128).

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

- 60000 % 128 = 96이므로 각 epoch의 마지막 batch는 B=96입니다.
- `selfcheck --all`의 shape trace(H=16, B=2)는 `(2, 784) -> (2, 16) -> (2, 16) -> (2, 10)`이었습니다.

**Forward → Loss → Backward → Update가 이 순서여야 하는 이유**

`train()`은 미니배치마다 아래 네 줄을 이 순서로 실행합니다.

1. `model.forward`
2. `criterion.forward`
3. `model.backward(criterion.backward())`
4. `optimizer.update`

각 단계는 바로 앞 단계가 만든 값을 사용합니다.

- **Forward:** 현재 파라미터로 logits를 계산합니다. 이때 각 층은 backward에 필요한 값을 저장해 둡니다. Affine은 입력 `x`, ReLU는 `mask`를 저장합니다.
- **Loss:** logits와 정답으로 손실 값 하나를 만듭니다. 이때 확률 `y_prob`와 정답 `y_true`를 저장합니다. 손실이 있어야 "얼마나, 어느 방향으로 틀렸는지"를 거꾸로 전달할 출발점이 생깁니다.
- **Backward:** Loss가 저장한 값으로 `dlogits`를 만들고, 층을 역순으로 지나며 각 층이 forward 때 저장한 값을 이용해 `dW`, `db`를 계산합니다. forward를 하지 않았다면 저장된 값이 없어서 계산할 수 없습니다.
- **Update:** backward가 채운 `grads`를 써서 파라미터를 고칩니다.

순서를 바꾸면 어떻게 되는지:

- backward 전에 update하면 이전 배치의 gradient로 파라미터를 고치게 됩니다.
- forward 전에 backward하면 이번 배치의 입력과 무관한 값이 쓰입니다.

## 2. 핵심 구현

아래 설명은 현재 `src/` 코드 기준입니다. shape은 MNIST baseline(B=128)으로 적었습니다.

### 2.1 Affine

- **`x @ W + b`에서 각 배열의 shape:**
  - 1층: `x (128, 784) @ W1 (784, 128) + b1 (128,) → (128, 128)`
  - 2층: `x (128, 128) @ W2 (128, 10) + b2 (10,) → (128, 10)`
  - `b`는 shape가 `(출력 수,)`라서 모든 행(샘플)에 똑같이 더해집니다(broadcasting).
  - 출력의 한 칸은 "그 샘플의 입력값들 × W의 한 열"을 곱해 더한 뒤 `b`의 해당 값을 더한 것입니다.
- **`dW = x.T @ dout`이 되는 이유:**
  - `W[i][j]`는 forward에서 입력 `x[·][i]`에 곱해져 출력 `j`에 더해졌습니다.
  - 그래서 `W[i][j]`를 조금 바꿨을 때 손실이 변하는 정도는 "그 입력값 × 출력 `j`에 대한 gradient"이고, 이것을 배치의 모든 샘플에 대해 더한 값이 됩니다.
  - 이것을 행렬로 한 번에 계산한 것이 `x.T @ dout`이고, 결과 shape는 `W`와 같습니다. 예: `(784, 128)`
- **`db`를 batch 방향으로 합산하는 이유:**
  - `b`는 모든 샘플에 똑같이 더해졌습니다.
  - 그래서 샘플마다의 gradient `dout`을 샘플 방향(axis=0)으로 더하면 `db`가 됩니다. shape는 `b`와 같은 `(출력 수,)`입니다.
- **forward 입력을 저장해야 하는 이유:**
  - backward의 `dW = self.x.T @ dout`에 forward 때의 입력이 다시 필요합니다.
  - 코드는 forward에서 `self.x`에 저장하고 backward에서 꺼내 씁니다.
  - 아래층으로 보내는 gradient는 `dx = dout @ W.T`이고, shape는 `x`와 같습니다.

### 2.2 ReLU

- **forward에서 저장한 mask:**
  - 입력에서 0 이하인 위치를 `self.mask`(`x <= 0`, bool 배열)로 저장합니다.
  - 그다음 입력을 복사한 배열에서 그 위치를 0으로 바꿔 반환합니다. 입력 배열 자체는 바꾸지 않습니다.
  - shape는 입력과 같습니다. 예: `(128, 128)`
- **backward에서 gradient가 0이 되는 위치와 이유:**
  - forward에서 0으로 바뀐 위치, 즉 `mask`가 True인 위치입니다.
  - 그 위치의 출력은 입력이 조금 변해도 계속 0이므로, 손실에 미치는 영향이 없습니다.
  - backward는 `dout`을 복사한 뒤 같은 `mask` 위치를 0으로 만들어 반환합니다.
  - ReLU는 학습할 파라미터가 없어서 `dW`, `db`가 없습니다.

### 2.3 SoftmaxWithLoss

- **logits와 확률의 차이:**
  - `model.forward`가 돌려주는 logits는 클래스별 점수입니다. 음수일 수 있고, 행의 합이 1이 아닙니다.
  - softmax는 모델(`TwoLayerNet`) 안에 없고, 손실 함수 `SoftmaxWithLoss.forward` 안에서 logits를 행마다 합이 1인 확률(`y_prob`)로 바꿉니다.
- **max-shift를 적용한 이유:**
  - 각 행에서 최댓값을 뺀 뒤 exp를 취합니다. 그래도 분자와 분모에 같은 값이 곱해지는 셈이라 확률은 바뀌지 않습니다.
  - 큰 logits에서 exp가 너무 커지는(overflow) 것을 막기 위한 처리입니다.
- **모든 logits가 같을 때 loss가 `ln(10)`인 이유:**
  - 모든 클래스의 확률이 1/10이 되므로, 정답 확률도 1/10입니다.
  - loss는 정답 확률의 −log를 평균한 값이므로 −log(1/10) = ln(10) ≈ 2.3026입니다.
  - 실제로 logits를 모두 0으로 넣었을 때 2.302585가 나왔습니다(3절).
- **gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:**
  - backward는 저장해 둔 `y_prob`를 복사하고, 정답 위치에서 1을 뺀 뒤, batch 크기로 나눕니다.
  - 정답 위치는 음수가 되어 "이 점수를 올려야 한다"는 방향이 되고, 나머지는 양수가 되어 "내려야 한다"는 방향이 됩니다.
  - forward에서 손실을 batch 평균으로 냈기 때문에 batch 크기로 나눕니다. 결과 shape는 logits와 같습니다. 예: `(128, 10)`

### 2.4 SGD와 학습 루프

- **gradient 반대 방향으로 이동하는 이유:**
  - gradient는 손실이 커지는 방향을 가리킵니다.
  - 그래서 `params[key] -= lr * grads[key]`로 반대 방향으로 조금(lr=0.1) 이동해 손실을 줄입니다.
- **파라미터를 제자리에서 갱신해야 하는 이유:**
  - `TwoLayerNet`의 `params` dict와 Affine 레이어의 `W`, `b`는 같은 배열을 공유합니다.
  - `-=`로 배열 내용을 직접 바꿔야 레이어가 쓰는 가중치도 함께 바뀝니다.
  - `params[key] = params[key] - ...`처럼 새 배열을 만들면, 레이어는 예전 배열을 계속 사용합니다.
- **한 미니배치에서 실행한 네 단계 (`train()` 기준):**
  1. `logits = model.forward(x_batch, train=True)`
  2. `loss = criterion.forward(logits, y_batch)`
  3. `model.backward(criterion.backward())`: 역순으로 Affine2 → ReLU → Affine1의 backward를 실행합니다. 끝나면 `grads["W1"]`, `grads["b1"]`, `grads["W2"]`, `grads["b2"]`가 각 층의 `dW`, `db`로 채워집니다.
  4. `optimizer.update(model.params, model.grads)`

  각 batch의 loss는 `batch_losses`에 쌓이고, epoch이 끝나면 그 평균이 `loss_history`에 기록됩니다.

## 3. 검증 결과

아래 결과는 모두 Claude Code가 실행했고, 2026-11-30 재실행에서도 같은 값이 나왔습니다. 본인이 직접 실행한 검증은 표 아래에 따로 적었습니다.

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | `selfcheck --day N` | `--day 1`: 13 passed, `--day 2`: 26 passed, `--day 3`: 10 passed | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | logits 전부 0: 2.302585 (ln 10 = 2.302585). 학습 전 모델(H=128, seed 0), x_train[:128]: 2.4359 | 출력층 forward |
| gradient check | 최대 상대 오차 (허용 1e-6) | H=16, x_train[:8], num_checks=6, 기본 atol=1e-8: 통과, 0.00e+00. 같은 조건 atol=0: 4.82e-08. x_train[:32], num_checks=50, atol=0: 1.69e-08 | backward와 수치 미분의 일치 |
| 학습 Smoke | 인공 데이터, Adam lr=0.001, 5 epochs | loss 1.650 → 0.007, W1·b1·W2·b2 모두 값 변화 확인 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/` | 36 passed (`selfcheck --all`도 36 passed, shape trace 성공) | 전체 불변조건 |

- gradient check가 기본 atol=1e-8에서 0.00e+00으로 나온 것은 작은 오차가 atol 아래로 흡수되었기 때문입니다. 그래서 atol=0으로 다시 실행해 실제 상대 오차를 기록했습니다.
- 인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐, MNIST 성능 목표가 아닙니다.
- **본인이 직접 실행한 검증 (본인 기록 기준):** `ReLU.forward` 작성 후 ReLU forward 테스트 3개 통과.
  - Claude Code 로그에는 이 실행 기록이 없습니다.
  - 과제 구현 작업을 시작할 때 Claude Code가 실행한 Day 1 forward 테스트(Affine forward 4개 + ReLU forward 3개) 7개는 모두 통과했습니다.

## 4. MNIST 실행 관찰

Claude Code가 실행했습니다 (notebook baseline과 같은 설정).

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 (seed 0) |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | test 97.05% (학습 전 같은 모델: 9.87%) |
| 실행 시간 | 첫 실행 11.3s, 재실행 21.7s (Windows 11, Python 3.13 venv, numpy 2.5.5; 실행 시간은 PC 상태에 따라 달라짐) |

- epoch별 loss: 0.4561, 0.2478, 0.1990, 0.1681, 0.1464, 0.1300, 0.1169, 0.1067, 0.0979, 0.0903
- 정확도는 실행 상태를 관찰하기 위한 값이며, 제출 통과 기준이 아닙니다.

**학습 전후 예측 비교**
- **학습 전:** test 10,000장 중 7,587장을 클래스 2로 예측해 거의 한 클래스로 쏠려 있었습니다. 정확도는 9.87%로, 10개 중 하나를 찍는 수준이었습니다.
- **학습 후:** test 앞 10장 중 9장을 맞혔습니다. 정답 `[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]`에 대해 예측은 `[7, 2, 1, 0, 4, 1, 4, 9, 6, 9]`였고, 5를 6으로 틀렸습니다.
- 이 값은 train 손실이 아니라 학습에 쓰지 않은 test 데이터에서 잰 것입니다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `Affine.forward` 실행 시 가중치 이름 오류 (정확한 오류 메시지: 기록 없음, 확인 필요) | 확인 필요 (기록 없음) | 확인 필요 (기록 없음) | `Affine.__init__`은 가중치를 `self.W`(대문자)로 저장하는데, forward에서 `self.w`(소문자)로 참조함 | 본인이 `self.W`로 수정했습니다(본인 기록 기준. Claude Code 작업 시작 시점에는 이미 `self.W`로 고쳐져 있어 로그에 오류 과정은 없음). 이후 Claude Code가 실행한 Day 1 forward 테스트 7개(Affine 4 + ReLU 3) 통과 |
| gradient check 최대 상대 오차가 `0.00e+00`으로 출력됨 (Claude Code 실행 중) | 오차가 실제로 0일 리는 없으므로 출력 방식이나 허용 오차 처리 문제 | H=16, x_train[:8], num_checks=6 | `gradient_check`의 기본 `atol=1e-8`보다 작은 차이가 상대 오차 계산에서 0으로 처리됨 | 같은 조건에서 `atol=0`으로 다시 실행해 4.82e-08 확인. 입력을 늘린 조건(x_train[:32], num_checks=50)에서 1.69e-08 확인 |
| 과제 시작 시 `selfcheck --day 1` 실패 (Claude Code 실행) | 환경 문제인지 미구현 TODO 때문인지 구분 필요 | `python tools/selfcheck.py --day 1` | 13개 실패 모두 TODO의 `NotImplementedError` 때문. 환경 오류는 아님. 단, conda가 설치되어 있지 않아 README의 conda 대신 프로젝트 `.venv`(Python 3.13)를 사용 | `.venv`에서 requirements 설치와 MNIST 다운로드 완료 후 같은 명령이 TODO 위치에서만 실패하는 것을 확인. TODO 구현 후 13 passed |

## 6. 참고와 AI 사용 기록

과제 README의 AI 활용 안내는 "TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다"입니다. 실제 사용은 이 안내와 다릅니다. TODO 8개 중 6개는 Claude Code가 작성했습니다. 이 사실을 그대로 기록합니다.

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI (ChatGPT) | Affine의 행렬 shape, forward에서 무엇을 반환하는지, ReLU의 mask와 입력 복사, NumPy 문법과 오류 메시지 해석 | `Affine.forward`, `ReLU.forward`를 직접 작성. `self.w` → `self.W` 이름 오류 수정 | 본인이 ReLU forward 테스트 3개 실행, 통과 (본인 기록 기준). Affine forward는 이후 Claude Code가 실행한 Day 1 forward 테스트에서 통과 확인 |
| AI (Claude Code) | TODO 6개 구현: `SoftmaxWithLoss.forward`, `SoftmaxWithLoss.backward`, `ReLU.backward`, `Affine.backward`, `SGD.update`, `train()` TODO 1~4 연결. 그 밖에 Python 환경(.venv) 준비, MNIST 다운로드, 전체 테스트·gradient check·Synthetic Smoke·MNIST baseline 실행과 결과 정리 | 해당 6개 TODO는 본인이 먼저 시도하지 않음 | 직접 검증하지 않음. Claude Code가 실행해 통과했다고 보고한 결과(3·4절)이며, 2026-11-30에 Claude Code가 다시 실행해 같은 값을 확인 |
| 영상 (3Blue1Brown 신경망 시리즈, 사전 학습) | 신경망 구조, 경사하강법, 역전파 영상 시청 (본인 진술 기준. 영상·강의·교재를 며칠에 걸쳐 나누어 봤으며, 날짜는 확인 필요). 경사하강법은 큰 흐름을 따라감. 역전파는 세부 계산이 어려웠음. 역전파 미적분 편은 시청 완료로 기록하지 않음 (확인 필요) | - | - (구현 코드와 직접 대조한 기록 없음) |
| 강의 (사전 학습) | 신경망 강의를 별도로 수강 (본인 진술 기준). 강의명과 날짜는 확인 필요 | - | - |
| 교재 (『밑바닥부터 시작하는 딥러닝 1』 PDF) | 읽음 (본인 진술 기준). 읽은 장·쪽수와 독서 날짜는 확인 필요 | - | - (구현 코드와 직접 대조한 기록 없음) |
| 동료 | 기록 없음 (참고했다면 본인 기입 필요) | - | - |

별도 기록: 학습 흐름 시각화 도구(`visualizer/`)도 Claude Code가 만들었습니다. 과제 TODO 구현이나 위 검증 수치와는 관련이 없습니다.

## 7. 회고

> 초안입니다. 실제 작업 기록(직접 작성한 범위, 질문한 내용)을 바탕으로 정리했으므로, 본인 생각과 다르면 고쳐 주세요.

- **이제 코드와 shape으로 설명할 수 있는 개념 (직접 작성·질문한 범위):**
  - `Affine.forward`에서 `x (B, 784) @ W (784, 128) + b (128,) → (B, 128)`로 shape이 맞물리는 방식
  - forward 결과를 반환하는 것
  - backward에 쓰려고 입력을 `self.x`에 저장하는 것
  - `ReLU.forward`에서 0 이하 위치를 mask로 저장하고, 입력을 복사한 배열에서 그 위치를 0으로 바꾸는 것
  - 속성 이름(`self.W`)을 `__init__`과 정확히 맞춰야 한다는 것
- **아직 설명하기 어려운 개념 (Claude Code가 작성해 직접 구현해 보지 않은 범위):**
  - `dW = x.T @ dout`처럼 backward 식이 그 모양이 되는 이유
  - softmax와 cross entropy를 합친 gradient가 `(확률 − one-hot) / B`가 되는 과정
  - gradient check가 비교하는 두 값의 의미
  - SGD 제자리 갱신이 학습에 미치는 영향
  - 이 부분은 테스트 통과 결과만 확인했고, 손으로 직접 따라가 본 기록은 없습니다.
  - 사전 학습으로 본 3Blue1Brown 영상에서도 경사하강법은 큰 흐름을 따라갔지만, 역전파는 세부 계산이 어려웠습니다.
- **다시 구현한다면 먼저 확인할 것:**
  - `__init__`에서 저장한 속성 이름과 shape
  - 각 함수의 입력·출력 shape를 작은 배열로 먼저 확인
  - backward TODO는 직접 작성한 뒤 gradient check로 확인
