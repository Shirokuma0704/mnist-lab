# 과제 - 신경망을 이용한 손글씨 숫자 인식 

딥러닝 프레임워크 없이 NumPy로 2층 신경망의 핵심 계산을 직접 구현하는 교육용 과제입니다.

목표는 MNIST 정확도 경쟁이 아닙니다. **한 미니배치가 Forward → Loss → Backward → Update를 지나는 과정**을 코드, 수식, 배열 shape으로 설명하고 핵심 forward/backward 계산을 직접 작성하는 것이 목표입니다.

세부 과제 안내는 함께 배포된 과제 문서 「과제 - 신경망을 이용한 손글씨 숫자 인식」을 먼저 읽으세요.

## 한 미니배치의 Forward → Loss → Backward → Update

학습의 전부는 `src/training.py`의 `train()` 안에 있는 다음 네 줄을 미니배치마다 반복하는 것입니다.

```python
for x_batch, y_batch in iterate_minibatches(x_train, y_train, batch_size, rng=rng):
    logits = model.forward(x_batch, train=True)       # 1. Forward
    loss = criterion.forward(logits, y_batch)         # 2. Loss
    model.backward(criterion.backward())              # 3. Backward
    optimizer.update(model.params, model.grads)       # 4. Update
```

기본 구성(784 → 128 → 10, batch 128, BatchNorm·Dropout 끔)에서 미니배치 하나의 shape은 다음과 같습니다.

```text
x_batch (128, 784), y_batch (128,)
  Forward   Affine1 -> (128, 128) -> ReLU -> (128, 128) -> Affine2 -> logits (128, 10)
  Loss      SoftmaxWithLoss: logits -> 확률 y_prob (128, 10) -> loss (scalar)
  Backward  dlogits (128, 10)
            <- Affine2: dW2 (128, 10), db2 (10,), dx (128, 128)
            <- ReLU:    dx (128, 128)
            <- Affine1: dW1 (784, 128), db1 (128,), dx (128, 784)
  Update    params[W1, b1, W2, b2] -= lr * grads[W1, b1, W2, b2]
```

| 단계 | 호출 | 하는 일 | 다음 단계에 남기는 값 | 구현 대상 (Day) |
| --- | --- | --- | --- | --- |
| 1. Forward | `TwoLayerNet.forward` → `Affine` → `ReLU` → `Affine` | 현재 파라미터로 클래스별 점수(logits)를 계산 | Affine은 입력 `self.x`, ReLU는 `self.mask` | `Affine.forward`, `ReLU.forward` (1) |
| 2. Loss | `SoftmaxWithLoss.forward` | logits를 확률로 바꾸고 정답 확률의 −log 평균을 계산 | `self.y_prob`, `self.y_true` | `SoftmaxWithLoss.forward` (1) |
| 3. Backward | `SoftmaxWithLoss.backward` → `TwoLayerNet.backward` (층 역순) | `(y_prob − one-hot) / B`에서 시작해 각 층의 `dW`, `db`, `dx`를 계산 | `model.grads`의 `W1`, `b1`, `W2`, `b2` | `SoftmaxWithLoss.backward`, `ReLU.backward`, `Affine.backward` (2) |
| 4. Update | `SGD.update` | gradient 반대 방향으로 파라미터를 제자리(`-=`)에서 갱신 | 갱신된 `model.params` (레이어와 같은 배열) | `SGD.update`, `train()` 네 줄 연결 (3) |

순서가 중요한 이유:
- Backward는 Forward와 Loss가 저장한 값(`self.x`, `self.mask`, `self.y_prob`)이 있어야 계산됩니다.
- Update는 Backward가 채운 `grads`가 있어야 합니다.
- 갱신된 파라미터는 다음 미니배치의 Forward에 쓰입니다.

미니배치가 끝나면:
- `iterate_minibatches`가 다음 128장을 내보냅니다. epoch마다 순서를 새로 섞고, 60000장이 128로 나누어떨어지지 않아 마지막 배치는 96장입니다.
- 배치별 loss는 `batch_losses`에 모입니다. epoch이 끝나면 그 평균이 `loss_history`에 기록됩니다.

`TwoLayerNet`, 데이터 처리, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가와 그래프 코드는 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

## 3일 진행

| Day | 주제 | 위 흐름에서의 범위 | 주요 검증 |
| ---: | --- | --- | --- |
| 1 | Forward, logits, loss | 1. Forward, 2. Loss | 작은 배열 값, shape, 초기 loss |
| 2 | Backward와 chain rule | 3. Backward | backward 실제 값, gradient check |
| 3 | SGD와 end-to-end 학습 | 4. Update와 네 줄 연결 | Synthetic Smoke, 전체 테스트, MNIST baseline 1회 |

- 정확도 임계값과 learning-rate·optimizer·hidden-size 비교는 필수가 아닙니다.
- 테스트를 빨리 통과했다면 추가 실험보다 수식, shape, 중간값, gradient 흐름을 먼저 설명하세요.
- 실제 MNIST에서는 고정 baseline을 한 번 실행해 loss 감소와 관찰 정확도만 기록합니다.

## 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

처음 전체 테스트가 실패하는 것은 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

conda 대신 Python 가상환경을 써도 됩니다. 예: `python -m venv .venv` 후 `pip install -r requirements.txt`. `.venv/`는 `.gitignore`에 포함되어 있습니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\mnist-lab
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

`mnist_lab.ipynb`를 Colab에서 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/mnist-lab`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

## AI 활용

AI는 수식과 shape 설명, NumPy API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 배열, 단위 테스트, gradient check 중 하나로 직접 검증하고 `LEARNING_LOG.md`와 `REPORT.md`에 기록합니다.

이 저장소에서 실제로 AI를 사용한 방식, 그리고 위 안내와 다른 점은 [`REPORT.md`](REPORT.md) 6절에 적었습니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

다음을 모두 완료하면 과제를 마친 것입니다.

- 전체 테스트와 gradient check 통과
- Synthetic Smoke에서 loss 감소와 parameter 변화 확인
- MNIST baseline 1회 실행과 loss 변화 기록
- `REPORT.md`와 AI·참고 기록 작성
- 핵심 계산을 코드 없이 수식과 shape으로 설명

높은 정확도나 여러 설정 실험은 완료 기준이 아닙니다.

검증 결과와 작업 기록은 [`REPORT.md`](REPORT.md)와 [`LEARNING_LOG.md`](LEARNING_LOG.md)에 있습니다.

## 학습 흐름 시각화 (선택, 보조 자료)

`visualizer/`는 위의 "한 미니배치의 Forward → Loss → Backward → Update"를 단계별로 보여 주는 로컬 페이지입니다. 과제 구현이나 검증 결과와는 별개로 Claude Code가 만든 보조 자료입니다.

화면 구성:
- 왼쪽: 단계 목록
- 가운데: 작은 예시 숫자가 입력 → 계산 → 결과로 바뀌는 장면
- 오른쪽: 지금 실행 중인 `src/` 코드 줄

TODO를 모두 구현한 뒤 프로젝트 루트에서 실행합니다.

```bash
python visualizer/capture_trace.py   # 실제 코드로 예시 값과 MNIST 첫 미니배치 실측값(trace.json) 생성
python visualizer/serve.py           # 브라우저에서 http://127.0.0.1:8765/visualizer/ 열기
```

자세한 내용은 [`visualizer/README.md`](visualizer/README.md)를 보세요.
