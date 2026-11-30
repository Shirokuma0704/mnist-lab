# MNIST 학습 흐름 시각화

`src/`의 실제 코드가 미니배치 하나를 처리하는 과정(Forward → Loss → Backward → Update → 다음 배치)을 12단계, 64개 동작으로 보여 주는 로컬 페이지입니다. 단계마다 작은 숫자를 화면에 놓고 **입력 → 계산 → 결과**가 바뀌는 모습을 한 동작씩 보여 줍니다.

- 왼쪽: 단계 목록 (클릭하면 그 단계의 첫 동작으로 이동)
- 가운데 위: 지금 하는 동작 한 문장
- 가운데: 값이 변하는 장면
  - 1단계: 사진 6장, batch_size=4. 번호를 [3, 0, 5, 1, 4, 2]로 섞고, 사진·정답 쌍을 한 쌍씩 x_batch, y_batch 자리에 복사합니다. 마지막 동작에서 실제 MNIST (128, 784), (128,)와 연결합니다.
  - Affine: 출력 한 칸을 고르면 입력 행과 가중치 열이 칠해지고, 곱셈식 `a×w + … + b = 결과`가 나타납니다.
  - ReLU: 0 이하 칸에 빨간 테두리를 친 뒤 mask를 만들고, 그 칸이 `−0.5 → 0`으로 바뀝니다.
  - Softmax: logits → 최댓값 빼기 → exp → 행 합으로 나누기(확률 막대) → 정답 확률 → loss.
  - 역전파: dW 한 칸이 어떤 입력과 어떤 gradient를 곱해 더한 값인지, dW·db가 grads의 어느 key로 가는지, dx가 어느 층으로 넘어가는지 표시합니다.
- 오른쪽: `src/`의 **현재 파일**을 그대로 불러와 보여 줍니다. 이 단계에서 쓰이는 줄은 옅게, **지금 동작에서 실행 중인 줄**은 진하게(▌ 표시) 강조하고 그 줄로 스크롤합니다. 재생하면 동작을 따라 강조 줄이 바뀝니다.
- "자세히 보기"(접힘): 왜 필요한가, 실제 shape, 호출 경로, MNIST 실측값 카드, 전체 흐름 다이어그램.

## 실행

프로젝트 루트(`mnist-lab/`)에서 실행합니다. `data/mnist.npz`가 필요합니다(`python download_mnist.py`).

```bash
python visualizer/capture_trace.py   # 실제 코드로 첫 미니배치를 실행해 visualizer/trace.json 생성
python visualizer/serve.py           # http://127.0.0.1:8765/visualizer/ 를 브라우저로 열기
```

Windows에서 프로젝트 `.venv`를 쓰는 경우:

```powershell
.\.venv\Scripts\python.exe visualizer\capture_trace.py
.\.venv\Scripts\python.exe visualizer\serve.py
```

`index.html`을 파일로 직접 열면(`file://`) 브라우저가 `src/` 파일을 읽지 못하므로 반드시 `serve.py`로 엽니다. 포트를 바꾸려면 `--port 9000`을 붙입니다.

## 조작

| 동작 | 버튼 | 키 |
| --- | --- | --- |
| 이전 / 다음 동작 (단계 경계도 넘어감) | ◀ 이전 / 다음 ▶ | ← / → |
| 자동 재생 / 일시정지 (동작당 약 2.5~4.5초) | ▶ 재생 | Space |
| 이 단계를 처음부터 재생 | ↺ 이 단계 다시 | |
| 1단계부터 재생 | ⏮ 처음부터 | |
| 단계 안의 특정 동작으로 이동 | 버튼 옆 점(●○○) 클릭 | |
| 특정 단계·동작으로 이동 | 왼쪽 목록 클릭, 또는 주소 `#2.4` (2단계 4번째 동작) | |
| 움직임(날아가는 카드, 칸 깜빡임) 켜기/끄기 | 움직임 켜짐/꺼짐 | |

움직임의 기본값은 OS의 "동작 줄이기(reduced motion)" 설정을 따릅니다. 그 설정이 켜져 있으면 처음에는 움직임이 꺼진 상태로 열립니다. 이때도 동작마다 바뀐 칸에 테두리가 표시되므로 값 변화를 따라갈 수 있습니다. 버튼으로 켜면 그 선택이 이 브라우저에 기억됩니다.

## 예시 숫자와 MNIST 실측값

- **예시 숫자 (주황 점선 테두리 안)**: 손으로 고른 작은 값입니다. 7×5 손그림 숫자 6장, 그리고 샘플 2개 · 입력 3칸 · 은닉 3칸 · 클래스 3개짜리 미니 신경망을 씁니다. 행렬과 결과 값(out, mask, logits, y_prob, loss, dlogits, dW, db, dx, 갱신 후 W)은 모두 `capture_trace.py`가 이 값을 `src/`의 `iterate_minibatches`, `TwoLayerNet(3, 3, 3)`, `SoftmaxWithLoss`, `SGD`에 그대로 넣어 `train()`과 같은 네 줄로 실행한 결과입니다. 화면이 직접 계산하는 것은 설명용 중간 식(행 합, 샘플별 −ln, `p − 1`)뿐입니다. 1단계의 섞인 순서 [3, 0, 5, 1, 4, 2]는 `rng.permutation`만 이 순서를 돌려주는 대역으로 바꿔서 실제 `iterate_minibatches`가 자르게 했습니다. Softmax 장면의 `shifted`, `exp`는 `losses.py` 안의 지역 변수라 같은 식으로 다시 계산했고, `y_prob`와 일치하는지 확인합니다.
- **MNIST 실측 (초록 상자)**: 각 단계의 마지막 동작과 "자세히 보기"에만 나옵니다. `capture_trace.py`가 `src/` 코드를 수정 없이 import 해서 `train()`과 같은 순서로 실제 첫 미니배치를 실행한 값입니다. 설정은 notebook의 MNIST baseline과 같습니다(784 → 128 → 10, BatchNorm·Dropout off, SGD lr 0.1, batch 128, seed 0). 레이어 인스턴스의 forward/backward를 관찰용으로 감싸 입력·출력만 복사합니다.
- "업데이트 후 같은 배치 loss"는 관찰용으로 forward를 한 번 더 계산한 값입니다. `train()`은 이 계산을 하지 않습니다.

`trace.json`에는 캡처할 때의 `src/*.py` SHA-1이 저장됩니다. 페이지 오른쪽 위 표시가 "코드 변경됨"으로 바뀌면 `capture_trace.py`를 다시 실행하세요.

## 코드 패널이 줄을 찾는 방법

`steps.js`의 각 단계(`code[].hl`)와 각 동작(`beats[].now`)에는 강조할 줄의 **전체 텍스트**가 적혀 있습니다. 여러 파일에 같은 줄이 있으면 `"activations.py|return out"`처럼 파일을 지정합니다. 페이지는 `src/` 파일을 불러와 해당 함수 범위에서 그 줄을 찾아 줄 번호를 계산합니다. 하드코딩된 줄 번호가 없으므로 위쪽에 줄이 추가돼도 맞게 따라갑니다. 줄 내용이 바뀌어 찾지 못하면 코드 패널에 빨간 경고가 뜹니다. 이때는 `steps.js`의 해당 문자열을 고치면 됩니다.

## 파일

| 파일 | 역할 |
| --- | --- |
| `capture_trace.py` | 실제 코드 실행 → `trace.json` |
| `serve.py` | `visualizer/`와 `src/*.py`만 제공하는 로컬 서버 (127.0.0.1, 캐시 끔) |
| `index.html`, `style.css`, `app.js` | 화면, 재생 제어, 코드 패널 |
| `steps.js` | 단계·동작 정의: 한 문장, 실행 중인 코드 줄, 장면 옵션, 자세히 보기 내용 |
| `scenes.js`, `scenes.css` | 가운데 장면(행렬, 곱셈식, 카드 이동 등) 그리기 |
| `trace.json` | 생성 파일 (다시 만들 수 있음) |
