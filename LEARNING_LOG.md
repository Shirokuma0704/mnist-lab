# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

---

## Day 1 - 2026-11-27

### 오늘 직접 구현한 것

- `src/layers.py` — `Affine.forward` (`self.x` 저장 및 `x @ self.W + self.b` 반환)
- `src/activations.py` — `ReLU.forward` (`self.mask = x <= 0` 저장, 입력 복사본에서 음수 0 처리)
- `src/losses.py` — `SoftmaxWithLoss.forward` (행별 max-shift, exp/행 합 정규화, `self.y_prob`·`self.y_true` 저장, 정답 클래스 확률 추출 후 `clip(1e-7, 1.0)`·`-np.log`·배치 평균)
- 커밋 `13a8b58` (`sangcheol` 브랜치), `python tools/selfcheck.py --day 1` 13 passed

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - `Affine 1`: `x (B, 784) @ W1 (784, 128) + b1 (128,) -> (B, 128)`
  - `ReLU`: `(B, 128) -> (B, 128)`
  - `Affine 2`: `(B, 128) @ W2 (128, 10) + b2 (10,) -> (B, 10)`
  - `SoftmaxWithLoss`: `logits (B, 10)`, `y_true (B,)` → 스칼라 손실 1개
- 손으로 확인한 계산:
  - `Affine` 2장 배치(교재 72쪽 숫자 기준): 출력 `[[0.3, 0.7, 1.1], [0.3, 0.6, 0.9]]`, shape `(2, 3)` (`np.allclose` 일치)
  - `ReLU`: `[[-0.5, 0.2], [1.3, -2.0]] -> [[0.0, 0.2], [1.3, 0.0]]`
  - `SoftmaxWithLoss`: `[2, 1, 0]` → 확률 `[0.665, 0.245, 0.090]`, 정답 0번 기준 loss `0.408`. `[102, 101, 100]`도 max-shift 후 동일 결과 확인
- 반드시 성립해야 하는 조건:
  - `ReLU.forward`는 원본 입력 `x`를 수정하지 않아야 함
  - `Softmax` 출력은 각 원소 `0~1`, 행별 합 `1.0`
  - 모든 `logits`가 같을 때 초기 loss는 `ln(10) ≈ 2.3026` (초기 `TwoLayerNet` 노트북 실측 `2.4359`)

### 막힌 지점과 해결 과정

- **ReLU mask 생성 (`src/activations.py`)**
  - 증상: `self.mask`에 불리언 배열이 들어가지 않고 PyCharm에서 "명령문이 아무 영향을 미치지 않음" 경고 발생
  - 내가 세운 가설: 배열 조건 비교를 `if`문으로 분기하거나 비교식만 적으면 `self.mask`가 갱신될 것으로 생각함
  - 시도 1: `if self.mask <= 0: self.mask = True` (배열 전체에 `if` 및 스칼라 대입)
  - 시도 2: `self.mask <= 0`만 작성해 비교 결과를 대입하지 않음
  - 해결: `self.mask = self.mask <= 0`으로 대입하도록 수정, `test_relu.py` forward 3 passed 확인 (`mask`는 `<= 0`, 0 치환은 `< 0`인 차이는 `x=0`에서 값이 같아 유지하고 Day 2에 다시 확인)
- **SoftmaxWithLoss 단계 분리와 브로드캐스팅 (`src/losses.py`)**
  - 증상: 확률 정규화 단계와 손실 평균 단계가 섞였고, 행 합 shape 불일치 및 4단계 인덱싱·메서드 오류 발생
  - 내가 세운 가설: softmax 단계에서 평균까지 처리하거나 `sum(axis=1)`만으로 행별 나눗셈이 될 것으로 생각함
  - 시도 1: 2단계(softmax)에 `np.mean`을 쓰고, 행 합에서 `keepdims=True`를 빼서 shape `(N,)`가 됨
  - 시도 2: 4단계에서 정답 클래스 인덱싱 누락, `.clip()` 반환값 미저장, `prob.log()`/`prob.arange()` 호출, 마이너스 부호 누락
  - 해결: 행 합에 `keepdims=True`를 넣어 `(N, 1)` 유지, 2단계(확률)→3단계(저장)→4단계(`prob[np.arange(prob.shape[0]), y_true]` → `clip` → `-np.log` → `mean`)로 분리. `test_softmax_with_loss.py` forward 6 passed, `selfcheck --day 1` 13 passed

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 (`밑바닥부터 시작하는 딥러닝`) | 행렬곱(68~72쪽), ReLU 비선형성(53·61~63쪽), softmax·overflow(77~82쪽), cross-entropy·배치 평균(101~106쪽) | 교재 72쪽 숫자로 2장 배치 손 계산 후 `Affine.forward` 출력과 `np.allclose` 비교 |
| AI | 행렬곱 shape 규칙, `keepdims=True` 누락 시 `N=10`에서 조용히 틀리는 브로드캐스팅 함정, `SoftmaxWithLoss` 2~4단계 순서 및 오류 위치 안내 | 작은 배열 콘솔 검사(`np.allclose`), `pytest` 단위 테스트, `selfcheck --day 1` 13 passed |

### 코드 없이 답할 질문 3개

1. `Affine.forward`가 입력 `x`를 저장해야 하는 이유: 역전파에서 `dW = x.T @ dout`을 계산할 때 forward 입력 `x`가 재료로 필요하기 때문이다.
2. `logits`와 확률의 차이: `logits`는 softmax 이전의 출력 점수로 음수를 포함한 임의의 실수이며 합이 1이 아니다. 확률은 softmax를 거쳐 각 값이 `0~1`이고 행 합이 `1`이 되며, 값의 크기 순서는 유지된다.
3. 모든 `logits`가 같을 때 loss가 `ln(10)`인 이유: max-shift 후 모든 칸의 exp 값이 같아져 10개 클래스 확률이 모두 `1/10`이 되고, 정답 클래스 손실이 `-log(1/10) = ln(10) ≈ 2.3026`이 되기 때문이다.

---

## Day 2 - 2026-11-28

### 오늘 직접 구현한 것

- `src/losses.py` — `SoftmaxWithLoss.backward` (`self.y_prob.copy()` → 정답 클래스 위치에서 1 빼기 → `batch_size`로 나누기)
- `src/activations.py` — `ReLU.backward` (`dout.copy()` → forward `self.mask` 위치 0 처리)
- `src/layers.py` — `Affine.backward` (`self.dW = self.x.T @ dout`, `self.db = dout.sum(axis=0)`, `dx = dout @ self.W.T`)
- 커밋 `c7f7e7a` (`sangcheol` 브랜치), `python tools/selfcheck.py --day 2` 26 passed (gradient check 포함)

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - `SoftmaxWithLoss.backward`: `dx (B, 10)` (`logits`와 동일)
  - `ReLU.backward`: `dx (B, 128)` (`dout`과 동일)
  - `Affine.backward`: `dW = x.T @ dout` (`W`와 동일), `db = dout.sum(axis=0)` (`b`와 동일), `dx = dout @ W.T` (`x`와 동일)
- 손으로 확인한 계산:
  - `(y - t) / N` 한 행의 합: 확률 합 `1` - 정답 one-hot 합 `1` = `0` (`N`으로 나눠도 `0`)
  - `db` 세로 합: `dout = [[1, 2], [3, 4], [5, 6]]`일 때 `b_0`를 `ε` 올리면 0열 3행의 변화 합이 `9ε`, `b_1`은 `12ε` → `db = [9, 12]`
  - `dW` 전치·순서: `x (2, 3)`, `dout (2, 2)`(단위행렬)일 때 `W (3, 2)` shape에 맞추면 `x.T @ dout = [[1, 4], [2, 5], [3, 6]]`
- 반드시 성립해야 하는 조건:
  - `SoftmaxWithLoss.backward`는 `self.y_prob` 원본을 변경하지 않아야 하며, `dx` 전체 합은 `0`에 가까워야 함
  - `ReLU.backward`는 forward에서 `x <= 0`이었던 위치(`self.mask`)의 gradient를 `0`으로 막아야 함
  - `gradient_check`에서 수치 미분과 해석적 미분(backward)의 최대 상대 오차가 `tol = 1e-6` 이하

### 막힌 지점과 해결 과정

- **SoftmaxWithLoss.backward 정답 빼기 (`src/losses.py`)**
  - 증상: `prob - self.y_true`로 계산하려다 `(B, 10)`과 정수 라벨 `(B,)`의 차원·의미 불일치 확인
  - 내가 세운 가설: `self.y_true`가 one-hot 벡터처럼 바로 뺄 수 있는 형태일 것으로 생각함
  - 시도 1: `prob - self.y_true` 직접 뺄셈 검토
  - 시도 2: 복사한 `prob`에서 `prob[np.arange(prob.shape[0]), self.y_true]` 위치만 `1` 빼고, `prob.shape[0]`으로 나누기 적용
  - 해결: `test_softmax_with_loss.py` 11 passed (`selfcheck --day 2` 8 failed로 감소)
- **Affine.backward의 `db` 대상과 `dx` 재료 (`src/layers.py`)**
  - 증상: `db`를 `self.b.sum(axis=0, ...)`으로 작성했고, `dx`를 `dW`·`db`에서 유도하는 것으로 혼동함
  - 내가 세운 가설: `db`는 `self.b`에서 합산하고, `dx`는 먼저 구한 `dW`·`db`와 `dout`을 조합해 구하는 것으로 생각함
  - 시도 1: `self.b.sum(axis=0, ...)` 작성 및 `keepdims` 여부 확인
  - 시도 2: `db` 대상을 `dout`으로 바꾸고 `keepdims` 없이 `dout.sum(axis=0)`으로 `(output_dim,)` 유지, `dx`는 `dout`과 `self.W.T`의 행렬곱으로 계산
  - 해결: `test_affine.py` 8 passed, `test_gradient_check.py` 2 passed, `selfcheck --day 2` 26 passed

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 (`밑바닥부터 시작하는 딥러닝` 161~166쪽) | Affine 계층 역전파의 행렬 shape 맞추기(식 5.13, 그림 5.29), 배치 편향 역전파 합산 | `x (2, 3)`, `dout (2, 2)` 손 계산 후 `test_affine.py`, `test_gradient_check.py` 통과 |
| AI | `y_true`가 `(B,)` 정수 라벨인 점과 브로드캐스팅 함정, 행렬곱 shape·전치(`.T`) 규칙, `dW`/`db`/`dx`가 `dout`에서 갈라지는 구조, `gradient_check` 개념 | `pytest tests/test_softmax_with_loss.py`, `test_relu.py`, `test_affine.py`, `test_gradient_check.py`, `selfcheck --day 2` 26 passed |

### 코드 없이 답할 질문 3개

1. `dW`, `db`, `dx`의 shape는 각각 무엇과 같아야 하는가: 각각 `W`, `b`, `x`의 shape와 같아야 한다.
2. `ReLU` backward에서 gradient가 0이 되는 위치는 어디인가: forward에서 ReLU에 의해 0이 된 자리, 즉 입력이 `0` 이하(`x <= 0`)였던 `self.mask` 위치이다.
3. `gradient check`는 어떤 두 gradient를 비교하는가: 같은 가중치 `W`에서 파라미터를 `±ε`만큼 흔들어 순전파로 계산한 수치 미분 기울기와, 역전파(`backward`)로 계산한 해석적 기울기(`dW`, `db`)를 비교한다. 검사 중 가중치 자체는 바뀌지 않는다.

---

## Day 3 - 2026-11-28

### 오늘 직접 구현한 것

- `src/optimizers.py` — `SGD.update` (`params`의 모든 key를 순회하며 `params[key] -= self.lr * grads[key]` 제자리 갱신)
- `src/training.py` — `train()`의 TODO 1~4 (`model.forward(x_batch, train=True)` → `criterion.forward(logits, y_batch)` → `criterion.backward()` & `model.backward(gradient)` → `optimizer.update(model.params, model.grads)`)
- `mnist_lab.ipynb` 전체 실행 및 MNIST baseline 1회 관찰 (커밋 `42b7be2`, `ed5ea5f`, `pytest tests/` 36 passed)

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - 미니배치 `x_batch (128, 784)`, `y_batch (128,)` → `logits (128, 10)` → `loss` 스칼라 → `gradient (128, 10)` → `model.grads` (`W1 (784, 128)`, `b1 (128,)`, `W2 (128, 10)`, `b2 (10,)`)
- 수식 및 실행 결과:
  - SGD: `params[key] -= lr * grads[key]` (`lr = 0.1`)
  - Synthetic Smoke: `loss 1.650 -> 0.007`, `all parameters changed: True`
  - MNIST baseline (`hidden_size=128`, `SGD lr=0.1`, `epochs=10`, `batch_size=128`, 파라미터 `101,770`개): `epoch 1` loss `0.4561` → `epoch 10` loss `0.0903`, 테스트 정확도 `97.05%` (재실행 노트북 출력 기준 `19.2s`)
- 반드시 성립해야 하는 조건:
  - `SGD.update`는 새 배열 대입이 아니라 제자리 갱신(`-=`)이어야 레이어가 공유하는 배열 값이 함께 바뀜
  - `train()` 미니배치 루프 내부에서는 전체 `x_train`/`y_train`이 아니라 `x_batch`/`y_batch`를 사용해야 함

### 막힌 지점과 해결 과정

- **SGD.update의 `dict` 연산 (`src/optimizers.py`)**
  - 증상: `params -= self.lr * grads`로 작성 시 `params`가 배열이 아니라 `dict`라 연산 불가
  - 내가 세운 가설: `params`와 `grads`에 바로 배열 연산을 적용할 수 있다고 생각함
  - 시도 1: `params -= self.lr * grads`
  - 해결: `for key in params:`로 각 키의 배열을 제자리 갱신하도록 수정 → `test_sgd.py` 4 passed
- **train() 인자 순서와 미니배치 변수 (`src/training.py`)**
  - 증상 1: `criterion.forward(y_train, logits)`로 인자 순서를 반대로 넘겨 `AxisError: axis 1 is out of bounds for array of dimension 1` 발생, `optimizer(model)` 호출 형태 오기입
  - 증상 2: 인자 순서를 고쳐 `test_training_smoke.py` 6 passed를 받았으나, 미니배치 루프 안에서 `x_batch`/`y_batch` 대신 전체 `x_train`/`y_train`을 사용하고 있었음(테스트 미검출, 코드 확인으로 발견)
  - 시도 1: `criterion.forward(logits, y_train)` 및 `optimizer.update(model.params, model.grads)`로 수정
  - 시도 2: `model.forward`와 `criterion.forward` 입력을 `x_batch`, `y_batch`로 교체
  - 해결: `test_training_smoke.py` 6 passed, 전체 `pytest tests/` 36 passed
- **노트북 `selfcheck()` Windows cp949 출력 오류 (`mnist_lab.ipynb`)**
  - 증상: 노트북 4번 셀 helper로 `selfcheck()` 실행 시 `UnicodeDecodeError: 'cp949'` 발생
  - 해결: 노트북 4번 셀 `run_pytest`/`selfcheck`의 `subprocess.run`에 `encoding='utf-8'` 추가(AI 지원) 후 노트북 전체 재실행 → `selfcheck` 1~3 정상 출력(13 / 26 / 10 passed)

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 제공 코드 (`src/optimizers.py`, `src/losses.py`) | `Adam.update`의 `params` dict 순회 구조, `SoftmaxWithLoss.forward(logits, y_true)` 인자 순서 | `test_sgd.py` 4 passed, `test_training_smoke.py` 6 passed |
| AI | `params` dict 위치 안내, `AxisError` 트레이스백의 `a = array([1, 1, 5, ...])` 확인, `train()`에서 `x_train`/`y_train` 사용 지점 지적, 노트북 helper `encoding='utf-8'` 수정 | `pytest tests/ -v` 36 passed, `mnist_lab.ipynb` 전체 실행 및 baseline 결과(`0.4561 -> 0.0903`, `97.05%`) 확인 |
| AI (Gemini) | 이 학습 로그와 `REPORT.md` 초안 작성 (Day 1~3 기록 정리), 전체 테스트 별도 실행 | 문서의 숫자를 노트북 저장 출력·테스트 결과와 대조 |

### 코드 없이 답할 질문 3개

1. `SGD`가 파라미터 배열을 제자리에서 갱신해야 하는 이유: `W = W - lr * dW`처럼 새 배열을 만들어 대입하면 `params` dict의 참조만 새 배열로 바뀌고, `Affine` 레이어가 공유하던 이전 배열은 그대로 남아 학습에 계속 쓰이기 때문이다.
2. `Forward`, `Loss`, `Backward`, `Update`가 이 순서인 이유: Loss는 Forward의 출력 `logits`가 필요하고, Backward는 Loss 단계에서 저장한 예측 확률과 정답이 필요하며, Update는 Backward가 계산해 채운 `grads`가 필요하기 때문이다.
3. `loss` 감소가 일반화 성능까지 보장하지 않는 이유: 학습 loss는 학습 데이터(`x_train`)만을 기준으로 계산되므로 과적합이 생길 수 있다. 따라서 일반화 성능은 학습에 쓰지 않은 테스트 데이터(`x_test`) 평가로 확인해야 한다.
