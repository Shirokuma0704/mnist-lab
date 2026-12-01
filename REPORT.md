# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| (확인 후 기입) | (확인 후 기입) | 백상철 (`sangcheol` 브랜치 개인 기준) | Day 1~3 TODO 개인 구현 후 월요일 팀 코드 리뷰·머지 예정 |

## 1. 전체 학습 흐름

실제 실행한 baseline 미니배치(`batch_size = 128`, `hidden_size = 128`, 마지막 배치는 `96`) 기준 shape입니다.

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
-> optimizer update           params(W1, b1, W2, b2) 제자리 갱신
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유:

- 각 단계가 바로 앞 단계의 출력이나 저장값을 입력으로 쓰기 때문이다.
- `Loss`는 `Forward`가 계산한 `logits`가 필요하고, `Backward`는 `Loss` 단계에서 저장한 예측 확률(`y_prob`)·정답(`y_true`)과 `Forward`에서 저장한 중간값(`x`, `mask`)을 바탕으로 현재 가중치에서의 `grads`를 계산한다.
- `Update`는 `Backward`가 채운 `grads`를 사용해 파라미터를 한 번에 갱신하므로, 기울기를 구하기 전에 가중치를 바꾸면 현재 출력과 맞지 않는 잘못된 갱신이 된다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:
  - 첫 번째 Affine: `x (128, 784) @ W1 (784, 128) + b1 (128,) -> (128, 128)`
  - 두 번째 Affine: `x (128, 128) @ W2 (128, 10) + b2 (10,) -> (128, 10)`
  - `b`는 브로드캐스팅으로 배치 내 모든 행에 동일하게 더해진다.
- `dW = x.T @ dout`이 되는 이유:
  - 가중치 $W_{i,j}$는 배치의 모든 샘플 $n$에서 입력 $x_{n,i}$와 곱해져 출력 $Y_{n,j}$에 기여한다.
  - 연쇄법칙에 따라 모든 샘플의 기여를 더하면 $dW_{i,j} = \sum_n x_{n,i} \cdot dout_{n,j}$가 되고, 이를 행렬곱으로 묶어 `W`와 같은 shape `(input_dim, output_dim)`에 맞추면 `(input_dim, B) @ (B, output_dim)` 즉 `x.T @ dout`이 된다.
- `db`를 batch 방향으로 합산하는 이유:
  - 편향 $b_j$는 forward에서 배치 내 모든 행(샘플 $B$개)의 $j$열에 더해졌다.
  - 덧셈 노드의 국소 미분은 `1`이므로 $b_j$에 모이는 기울기는 `dout`의 $j$열 전체를 세로(`axis=0`)로 합산한 값이 되며, 결과 shape은 `(output_dim,)`으로 `b`와 같다.
- forward 입력을 저장해야 하는 이유:
  - backward에서 `dW = self.x.T @ dout`을 계산할 때 forward 시점의 입력 `x`가 재료로 필요하기 때문이다.

### 2.2 ReLU

- forward에서 저장한 mask:
  - 입력 `x <= 0`인 위치를 `True`로 기록한 불리언 배열(`self.mask`).
- backward에서 gradient가 0이 되는 위치와 이유:
  - forward에서 입력이 `0` 이하였던 위치(`self.mask`가 `True`인 칸). 해당 구간에서는 출력이 `0`으로 잘려 국소 미분이 `0`이므로, 뒤에서 넘어온 `dout`이 통과하지 못하고 `0`으로 차단된다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
  - `logits`는 마지막 Affine의 출력 점수로 음수를 포함한 임의의 실수이며 행 합이 `1`이 아니다.
  - 확률은 `logits`에 softmax를 적용해 각 원소가 `0~1` 사이이고 행별 합이 `1`이 된 값이며, 클래스 간 크기 순서는 그대로 유지된다.
- max-shift를 적용한 이유:
  - `logits` 값이 크면 `np.exp` 계산 시 부동소수점 오버플로우(`inf`, 이후 `inf / inf = nan`)가 발생한다.
  - 각 행에서 그 행의 최댓값을 빼면 최댓값이 `0`이 되어 오버플로우를 막을 수 있고, 분자·분모에 같은 양수 $e^{-c}$를 곱한 것과 같아 softmax 확률 값은 수학적으로 동일하다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
  - max-shift 후 모든 원소가 `0`이 되어 `exp(0) = 1`로 같아지고, 10개 클래스 확률이 모두 `1/10`이 된다.
  - 정답 클래스 손실은 $-\log(1/10) = \ln(10) \approx 2.3026$이 된다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
  - 정답 클래스 위치는 `확률 - 1`(0 이하)로 점수를 높이는 방향, 오답 클래스 위치는 `확률`(0 이상)로 점수를 낮추는 방향의 오차 신호가 된다.
  - 각 행에서 확률 합 `1`에서 정답 one-hot 합 `1`을 빼므로 행 합(및 전체 합)은 `0`이 되며, forward에서 배치 평균을 냈으므로 backward에서도 `batch_size`로 나눠 스케일을 맞춘다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
  - gradient는 현재 위치에서 loss가 커지는 방향을 가리키므로, loss를 줄이려면 반대 방향(`-lr * grad`)으로 이동해야 한다.
- 파라미터를 제자리에서 갱신해야 하는 이유:
  - `TwoLayerNet.params` dict와 각 `Affine` 레이어는 같은 NumPy 배열 객체를 공유한다.
  - `params[key] = params[key] - self.lr * grads[key]`처럼 새 배열을 만들어 대입하면 dict의 참조만 새 배열로 바뀌고 레이어는 이전 배열을 계속 참조해 학습이 진행되지 않는다. `-=`로 배열 내용을 제자리에서 수정해야 레이어 가중치도 함께 바뀐다.
- 한 미니배치에서 실행한 네 단계:
  1. Forward: `logits = model.forward(x_batch, train=True)`
  2. Loss: `loss = criterion.forward(logits, y_batch)`
  3. Backward: `gradient = criterion.backward()` → `model.backward(gradient)`
  4. Update: `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | `Affine` `(2,2)@(2,3)+(3,)`, `ReLU` `[-2,-0.5,0,0.5,2]`, `Affine.backward` `(4,784)` 등 | 기대값 일치(`[[10,12,14],[20,26,32]]`, `[0,0,0,0.5,2]`), shape 일치 | 값과 shape |
| 초기 loss | `TwoLayerNet(seed=0)`, `x_train[:128]` (`ln(10) = 2.3026`과 비교) | `2.4359` (첫 샘플 확률 합 `1.0`) | 출력층 forward |
| gradient check | `pytest tests/test_gradient_check.py -v -s` (2건) 및 노트북 `x_train[:8]` (`tol=1e-6`, `atol=1e-8`) | 모두 통과, 최대 상대 오차 `0.00e+00` (`abs_diff <= atol` 범위) | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 1,000샘플 (`test_training_smoke.py` 6건 + 노트북) | `1.650 -> 0.007`, `all parameters changed: True` | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` (`conda env mnist-nn`) | `36 passed` (`5.70s`), `selfcheck` Day 1~3 통과 (`13 / 26 / 10`) | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | `128` |
| optimizer / learning rate | `SGD` / `0.1` |
| epochs / batch size | `10` / `128` |
| 파라미터 수 | `101,770` (`784×128 + 128 + 128×10 + 10`) |
| 첫 epoch loss | `0.4561` (1 epoch 미니배치 평균; 학습 전 초기 loss는 `2.4359`) |
| 마지막 epoch loss | `0.0903` |
| 관찰한 정확도 | `97.05%` (`x_test` 10,000장 기준) |
| 실행 시간 | `19.2s` (노트북 최종 저장 출력 기준; 첫 실행 `16.1s`) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

테스트 앞 10개 샘플(`target: [7 2 1 0 4 1 4 9 5 9]`) 기준, 학습 전에는 `[3 2 2 3 2 2 2 2 1 0]`으로 특정 클래스(2)에 치우쳐 1개만 맞혔으나, 10 epoch 학습 후에는 `[7 2 1 0 4 1 4 9 6 9]`로 10개 중 9개를 맞혔다(5를 6으로 오분류 1건).

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `ReLU.forward`에서 `self.mask`가 갱신되지 않고 PyCharm 경고("아무 영향을 미치지 않음") 발생 | 배열 비교식만으로 `self.mask`가 바뀐다고 생각함 | `[[-0.5, 0.2], [1.3, -2.0]]` | 배열에 `if`를 쓰거나 비교 결과(`self.mask <= 0`)를 변수에 대입하지 않음 | `self.mask = self.mask <= 0` 대입 후 `test_relu.py` forward 3 passed |
| `SoftmaxWithLoss.forward`에서 확률과 손실 계산이 섞이고 행 합 shape이 `(N,)`가 됨 | `sum(axis=1)`만으로 행별 나눗셈이 되고 2단계에 `np.mean`을 넣어도 된다고 생각함 | `[2, 1, 0]` 및 `[102, 101, 100]` | `keepdims=True` 누락으로 `(N,)` 브로드캐스팅 오류 위험, 평균 단계 혼입, `.clip()` 반환값 미저장·`prob.log()` 오기입 | `keepdims=True` 적용 및 2→3→4단계 분리 후 `test_softmax_with_loss.py` forward 6 passed |
| `SoftmaxWithLoss.backward`에서 `prob - self.y_true` 차원·의미 불일치 | `y_true`가 one-hot처럼 바로 뺄 수 있는 배열이라고 생각함 | `(N, 10)` 확률과 `(N,)` 정수 라벨 | `y_true`는 `(batch_size,)` 정수 인덱스이므로 정답 위치에서만 `1`을 빼야 함 | `prob[np.arange(prob.shape[0]), self.y_true]`에서 `1`을 빼고 `batch_size`로 나눠 `test_softmax_with_loss.py` 11 passed |
| `Affine.backward`에서 `db`를 `self.b.sum`으로 작성, `dx` 재료 혼동 | `db`는 `self.b`에서 합산하고 `dx`는 `dW`·`db`에서 유도한다고 생각함 | `x (2, 3)`, `dout (2, 2)` | `dW`·`db`·`dx`는 모두 `dout`에서 갈라지며 `db`는 `dout.sum(axis=0)`, `dx`는 `dout @ self.W.T` | 수정 후 `test_affine.py` 8 passed, `test_gradient_check.py` 2 passed |
| `train()`에서 `AxisError: axis 1 is out of bounds` 및 전체 배치 사용 | `criterion.forward` 인자 순서와 루프 입력 변수를 혼동함 | `test_training_smoke.py` 실행 트레이스백 및 코드 확인 | `criterion.forward(y_train, logits)`로 인자 순서 반대, 수정 후에도 `x_batch`/`y_batch` 대신 `x_train`/`y_train` 사용(테스트 미검출) | `logits, y_batch` 순서와 `x_batch`/`y_batch`로 교체 후 `pytest tests/` 36 passed |
| Windows 노트북 `selfcheck()` 셀에서 `UnicodeDecodeError: 'cp949'` 발생 | `selfcheck.py` 코드 오류로 추정 | 노트북 4번 셀 `selfcheck(1~3)` | `PYTHONIOENCODING=UTF-8` 자식 출력(UTF-8)을 `subprocess.run(text=True)`가 `cp949`로 디코딩함 | 4번 셀 helper에 `encoding='utf-8'` 추가 후 노트북 재실행, `selfcheck` 1~3 정상 출력 (`ed5ea5f`) |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 (`밑바닥부터 시작하는 딥러닝`) | 행렬곱(68~72쪽), ReLU 비선형성(53·61~63쪽), softmax·overflow(77~82쪽), CE(101~106쪽), Affine 역전파(161~166쪽) | 각 층 구현 전에 교재 숫자와 작은 배열로 손 계산 선행 | `np.allclose` 콘솔 비교, 단위 테스트 통과 |
| 제공 코드 (`src/optimizers.py`, `src/losses.py`) | `Adam.update`의 `params` dict 순회 방식, `SoftmaxWithLoss.forward` 시그니처 | `SGD.update`와 `train()` 네 단계 먼저 작성 후 에러 확인 | `test_sgd.py` 4 passed, `test_training_smoke.py` 6 passed |
| AI (개념·디버깅 안내) | 행렬곱 shape/전치 규칙, `keepdims`·`(N,10)-(N,)` 브로드캐스팅 함정, `SoftmaxWithLoss` 단계 순서, `dW`/`db`/`dx` 구조, `train()`의 `AxisError` 원인 및 `x_batch` 누락 위치 안내 | 각 TODO 코드를 직접 먼저 작성하고 실패 출력·질문을 기준으로 원인 확인 | 수정 후 `pytest tests/ -v` 36 passed, `gradient_check` 통과, `selfcheck` 1~3 통과 |
| AI (제공 도구 환경 수정) | Windows 노트북 4번 셀 `run_pytest`/`selfcheck` helper의 `cp949` 디코딩 오류에 `encoding='utf-8'` 추가 | 노트북 전체 실행 후 `cp949` 에러 로그 확인 | 노트북 전체 재실행으로 `selfcheck` 1~3 정상 출력 확인 (커밋 `ed5ea5f`) |
| AI (Gemini, 문서 초안) | 학습 기록·로그를 바탕으로 `REPORT.md`·`LEARNING_LOG.md` 초안 작성, 전체 테스트 별도 실행 (`36 passed`, `5.70s`) | Day 1~3 TODO 구현과 디버깅 기록을 먼저 남김 | 문서의 숫자를 노트북 저장 출력·테스트 결과와 대조 (초기 loss 실행 조건 `x_train[:128]`로 정정) |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
  - 2층 신경망 전체의 forward/backward 배열 shape 흐름(`(B, 784) -> (B, 128) -> (B, 10) -> scalar` 및 `dW`/`db`/`dx` shape 일치 규칙)
  - `SoftmaxWithLoss`의 max-shift, 초기 loss `ln(10)`, `(확률 - 정답 one-hot) / B` 행 합이 `0`이 되는 이유
  - `ReLU`의 `mask` 차단 원리와 `SGD` 제자리 갱신(`-=`)이 필요한 이유(공유 배열 객체 참조)
  - `Forward -> Loss -> Backward -> Update` 네 단계의 의존 순서와 학습 loss 감소 vs 테스트 정확도의 차이
- 아직 설명하기 어려운 개념:
  - `Affine` 출력 `[i, j]` 칸에 대응하는 `b` 인덱스(`b[j]`)나 `ReLU` 제거 시 접히는 가중치 행렬의 최종 shape처럼 행·열 기준을 빠르게 짚는 부분
  - `gradient check`(수치 미분 vs 해석적 미분)를 "기울기 계산"과 "가중치 업데이트"로 분리해 바로 설명하는 부분
  - 이번 과제 제공 코드 범위인 `BatchNorm`, `Dropout`, `Adam` 내부 수식과 `Softmax` 단독 `Jacobian` 유도
- 다시 구현한다면 먼저 확인할 것:
  - `axis` 연산(`sum`, `max`)에서 `keepdims` 여부와 결과 shape을 먼저 확인해 `N == num_classes` 같은 우연한 브로드캐스팅 함정을 피하기
  - 테스트를 통과하더라도 미니배치 루프 변수(`x_batch`/`y_batch` vs `x_train`/`y_train`)처럼 테스트가 놓칠 수 있는 입력을 코드로 한 번 더 확인하기
  - `ReLU`의 불필요한 `x.copy()`나 `SoftmaxWithLoss`의 변수명 덮어쓰기처럼 동작은 같아도 가독성이 떨어지는 부분을 구현 직후 정리하기
