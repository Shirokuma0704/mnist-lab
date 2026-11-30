<div align="center">

# NumPy로 바닥부터 구현한 MNIST 2층 신경망

**Krafton Jungle WEEK14 · Team <!-- 팀 번호 기입 -->** · [@Shirokuma0704](https://github.com/Shirokuma0704) · [@a01030704572-bit](https://github.com/a01030704572-bit) · [@pandora7733](https://github.com/pandora7733)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![Pytest](https://img.shields.io/badge/pytest-36%20passed-2EA44F)

딥러닝 프레임워크 없이 **NumPy만으로** `Forward → Loss → Backward → Update` 를 직접 구현했습니다.
이 README 는 그 결과보다 **"맞다"를 어떻게 확인했는지**를 이야기합니다.

</div>

<!-- 협업 방식 한 줄: 팀원 전원이 각자 브랜치에서 Day 1~3 핵심 TODO를 개인 구현한 뒤 리뷰를 거쳐 최종 브랜치에 머지했습니다. -->

---

## 1. 입력 `(128, 784)` 에서 기울기가 되돌아오는 길

```mermaid
flowchart LR
    X["x_batch (128, 784)"] --> A1["Affine 1 (128, 128)"]
    A1 --> R["ReLU (128, 128)"]
    R --> A2["Affine 2 / logits (128, 10)"]
    A2 --> L["SoftmaxWithLoss (scalar)"]
    L -. "dlogits (128, 10)" .-> A2B["Affine 2 backward (dW2, db2, dx)"]
    A2B -. "dx (128, 128)" .-> RB["ReLU backward (mask 차단)"]
    RB -. "dx (128, 128)" .-> A1B["Affine 1 backward (dW1, db1, dx)"]
    A1B -. "grads" .-> U["SGD update (제자리 -=)"]
```

| 층 | forward | backward | 한 줄 포인트 |
| --- | --- | --- | --- |
| `Affine` | `x @ W + b`, 입력 `x` 저장 | `dW = x.T @ dout`, `db = dout.sum(axis=0)`, `dx = dout @ W.T` | 셋 다 `dout` 에서 갈라지고, 배치 `N` 장 몫은 행렬곱 안에서 더해짐 |
| `ReLU` | `x <= 0` 자리를 `mask` 로 기억 | `mask` 자리만 기울기 0 | forward 에서 기억한 것으로 backward |
| `SoftmaxWithLoss` | max-shift → softmax → cross-entropy 평균 | `(prob − one_hot) / N` | 둘을 한 층으로 묶으면 log 가 softmax 의 exp 를 풀어 `−z_y + log Σe^z` 가 되고, 이걸 미분하면 이 한 줄만 남음 |
| `SGD` | | `params[k] -= lr * grads[k]` | `=` 로 쓰면 dict 만 새 배열을 가리키고, 레이어의 `self.W` 는 예전 배열을 계속 봄 |

- **결과**: loss 가 학습 전 `2.4359` (`ln 10 ≈ 2.30` 근처, 10개 중 찍기 수준) → 1 epoch 평균 `0.4561` → 10 epoch 평균 `0.0903` 으로 내려갔습니다.

![테스트 앞 10장의 학습 전후 예측](assets/predictions.png)

---

## 2. 36 passed 인데 틀렸다

`train()` 의 미니배치 루프 안에서 `x_batch`/`y_batch` 대신 **전체 `x_train`/`y_train`** 을 넘기고 있었습니다.
그런데도 `test_training_smoke.py` 6 passed, 전체 `pytest tests/` 36 passed 였습니다. 버그는 테스트가 아니라 코드를 읽다가 발견했습니다.

**왜 통과했을까요?** Smoke 테스트는 loss 가 유한한지, 첫 loss 가 `ln 10` 근처인지, 줄어드는지, 파라미터가 바뀌는지, 학습 데이터에 맞는지만 확인합니다.
매 스텝 전체 배열로 갱신해도(full-batch) 이 다섯은 모두 만족합니다. 루프가 미니배치를 실제로 쓰는지는 어떤 테스트도 보지 않았습니다.

**그래서 일부러 깨 봤습니다.** 같은 baseline (`seed=0`, 10 epoch) 에서 한 군데씩만 바꿨습니다.

![같은 baseline 에서 한 군데만 바꿨을 때의 loss 곡선](assets/loss-curves.png)

| 일부러 바꾼 것 | 검산 | 테스트 정확도 |
| --- | --- | --- |
| 바꾸지 않음 | gradient check 통과 | `97.05%` |
| `SGD` 를 `-=` 대신 `=` 로 갱신 | gradient check 범위 밖 (갱신 단계는 안 봄) | `9.87%` (찍기 수준) |
| `ReLU` 를 빼고 그대로 통과시킴 (forward·backward 모두 항등) | **gradient check 통과** (`0.00e+00`) | `92.30%` |

- `=` 로 갱신하면 dict 의 `W1` 만 새 배열이 되고, 레이어가 들고 있는 `W1` 은 10 epoch 내내 처음 값 그대로였습니다.
- `ReLU` 를 빼도 gradient check 는 통과합니다. backward 가 틀린 forward 를 정확히 미분하고 있기 때문입니다. 대신 두 층이 하나의 선형 변환으로 접혀서 정확도가 떨어집니다.

---

## 3. 그래서 검증마다 경계를 나눴다

![검증 도구마다 보는 구역](assets/verification-map.png)

| 검증 | 보장하는 것 | 보장하지 못하는 것 | 우리가 실제로 본 것 |
| --- | --- | --- | --- |
| 층별 테스트 (28개) | 층 하나하나의 값·shape | 층을 이어 붙인 **학습 루프**가 맞는지 | 루프에 `x_train` 을 넣은 채로도 전부 통과 (전체 36개 = 층별 28 + Smoke 6 + gradient check 2) |
| Synthetic Smoke | 4단계가 연결되고 loss 가 줄며 가중치가 바뀜 | 루프가 **미니배치**를 실제로 쓰는지 | 전체 배열로 갱신해도 loss 는 줄어듦 |
| Gradient Check | backward 가 **지금의 forward** 를 미분한 값과 일치 | forward 자체가 맞는지 | `ReLU` 를 뺀 틀린 forward 도 통과. 노트북은 파라미터 12,730개 중 24칸만 무작위 검사. `0.00e+00` 은 차이가 `atol 1e-8` 이하라서 0 으로 처리한 값 |
| 테스트 정확도 `97.05%` | 학습이 정상적으로 돌았음 | 최적 설정인지 | 정확도는 목표가 아니라 확인용 |

- **수치 미분은 왜 학습에 안 쓰나**: 파라미터 하나에 forward 2번이라, 101,770개면 한 스텝에 203,540번입니다. 그래서 학습은 역전파로 하고, 수치 미분은 검산(gradient check)에만 씁니다.
- **다음 단계**: 다음 과제의 PyTorch `autograd` 가 자동으로 해 주는 일이, 이번에 손으로 쓴 `backward` 입니다.
- **구조의 한계**: `28×28` 이미지를 `784` 줄 하나로 펴는 순간 위아래 이웃 픽셀 관계가 사라집니다. 실제 이미지 문제에서 이웃 관계를 그대로 쓰는 CNN 을 쓰는 이유입니다.

---

## 더 보기

- 층별 수식과 구현, 검증 결과 전체, 오류 6건, AI 사용 기록, 회고: **[REPORT.md](./REPORT.md)**
- 학습 로그: **[LEARNING_LOG.md](./LEARNING_LOG.md)**

<details>
<summary>빠른 실행 방법 (로컬 Conda / Colab)</summary>

```bash
git clone https://github.com/Shirokuma0704/mnist-lab.git
cd mnist-lab

conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --all
```

- `data/mnist.npz`는 `.gitignore`에 포함되어 있어 커밋하지 않습니다.
- Windows 노트북에서 `selfcheck()` 실행 시 `cp949` 인코딩 오류가 나면 `subprocess.run(..., encoding="utf-8")`을 지정해야 합니다.

</details>
