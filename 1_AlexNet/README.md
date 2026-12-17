# 개인공부 01 · AlexNet

**AlexNet은 한 장의 이미지를 두 GPU에서 어떻게 처리했을까?** 2012년 논문의 그림 2를 원본 코드의 `layers-145.cfg`와 대조하고, 같은 연결 구조로 직접 학습과 테스트를 해 본다.

[논문 PDF](./AlexNet-2012.pdf) · [모델 구조](./original/layers/layers-145.cfg) · [학습 설정](./original/layers/layer-params-145.cfg) · [PyTorch 실행 코드](./alexnet.py)

## 1. 두 GPU가 나눠 계산하는 것

GPU 0과 GPU 1은 **같은 RGB 이미지 전체**를 받는다. 첫 번째 합성곱에서 각 GPU는 별도로 학습하는 필터 48개를 적용한다. 첫 층의 전체 출력은 48 + 48 = 96채널이다. 두 경로가 분리되어 있다가 서로의 출력도 읽는 지점이 그림 2의 대각선이다.

```mermaid
flowchart TD
    I["RGB 이미지 한 장"] --> A["GPU 0 · Conv1a · 48"]
    I --> B["GPU 1 · Conv1b · 48"]
    A --> C["Conv2a → Pool2a · 128"]
    B --> D["Conv2b → Pool2b · 128"]
    C --> E["Conv3a · 192"]
    D --> F["Conv3b · 192"]
    C -.-> F
    D -.-> E
    E --> G["Conv4a · 192"]
    F --> H["Conv4b · 192"]
```

점선은 다른 GPU에서 계산한 특징 맵을 가져오는 연결이다. 그림은 채널 연결에 집중해 일부 정규화·활성화·풀링 연산을 생략했다.

### Conv3의 입력 256채널은 어디서 나올까?

[conv3a와 conv3b 설정](./original/layers/layers-145.cfg#L135-L162)을 함께 읽으면 알 수 있다.

| 설정 | 의미 |
|---|---|
| `inputs=pool2a,pool2b` | 두 경로의 출력을 모두 읽는다. |
| `channels=128,128` | 입력 채널이 128개씩 두 묶음이므로 필터 하나가 총 256채널을 본다. |
| `filters=192,192` | 각 입력의 계산 결과는 같은 192개 출력 채널에 더해진다. |
| `gpu=0` 또는 `gpu=1` | Conv3a와 Conv3b는 서로 다른 가중치로 각각 192채널을 만든다. |

결과적으로 **Conv3 한 경로의 입력은 256채널, 출력은 192채널**이다. 두 경로의 출력을 합쳐 세면 384채널이다. Conv4부터는 같은 GPU에서 만든 특징만 받는다.

| 층 | 각 경로의 입력 | GPU 0 출력 | GPU 1 출력 | 전체 출력 |
|---|---|---:|---:|---:|
| Conv1 | RGB 3채널 | 48 | 48 | 96 |
| Conv2 | 같은 경로의 48채널 | 128 | 128 | 256 |
| Conv3 | 양쪽의 128 + 128채널 | 192 | 192 | 384 |
| Conv4 | 같은 경로의 192채널 | 192 | 192 | 384 |
| Conv5 | 같은 경로의 192채널 | 128 | 128 | 256 |
| FC1 | 양쪽을 펼친 6 × 6 × 256개 | 2,048 | 2,048 | 4,096 |
| FC2 | 양쪽의 4,096개 | 2,048 | 2,048 | 4,096 |
| FC3 | 양쪽의 4,096개 | 1,000 | — | 1,000 |

두 GPU가 비슷한 특징을 학습할 수도 있다. 필터가 반드시 서로 달라야 한다는 제약은 없다. 실제 실험에서는 한쪽 경로가 색상에 덜 민감하고 다른 쪽이 색상에 더 민감한 필터를 학습했다. 논문 6.1절과 그림 3에서 두 그룹을 비교할 수 있다.

## 2. 원본 Python 코드는 CFG를 어떻게 읽을까?

| 순서 | 파일과 위치 | 확인할 내용 |
|---|---|---|
| 1 | [convnet.py · 옵션 등록](./original/convnet.py#L174-L180) | `--layer-def`로 모델 구조 파일을, `--layer-params`로 학습 설정 파일을 받는다. |
| 2 | [convnet.py · init_model_state](./original/convnet.py#L37-L42) | 두 파일 경로를 `LayerParser.parse_layers()`에 전달한다. |
| 3 | [layer.py · parse_layers](./original/layer.py#L278-L315) | 섹션별로 `type`을 읽고 같은 이름의 학습 설정을 연결한다. |
| 4 | [layer.py · GPU 선택](./original/layer.py#L375-L382) | `gpu`가 생략되면 첫 입력 레이어가 사용하는 GPU 번호를 따른다. |
| 5 | [convnet.py · init_model_lib](./original/convnet.py#L28-L35) | 구성한 레이어 정보를 C++ 및 CUDA 모듈에 전달한다. |

예를 들어 [conv4b](./original/layers/layers-145.cfg#L177-L190)는 `gpu`를 별도로 지정하지 않는다. 입력이 `conv3b`이므로 GPU 1에서 계산한다.

**224에서 55가 되는 이유**도 원본에서 확인할 수 있다. [layer.py](./original/layer.py#L1004)는 첫 합성곱의 한 변을 `1 + ceil((224 − 11) / 4) = 55`로 계산한다. 아래 실행 코드는 오른쪽과 아래쪽을 3픽셀씩 채워 같은 출력 크기를 만든다.

## 3. 직접 실행하기

[original](./original)은 컴퓨터역사박물관이 공개한 원본 중 관련 소스와 145 설정 한 쌍을 수정 없이 보존한 폴더다. 원본은 Python 2 문법을 사용한다. 공개본에는 `gpumodel.py`, `data.py`, `options.py`, `util.py`와 일부 CUDA 빌드 의존성이 빠져 있다.

실행에는 [alexnet.py](./alexnet.py)를 사용한다. 이 학습용 PyTorch 구현은 원본의 두 CFG에서 연결 관계, 초기화, 정규화, 드롭아웃, 모멘텀과 가중치 감쇠 등을 읽는다. 원본 Python 2 파일과 CUDA 모듈을 빌드할 필요가 없다.

### 설치와 구조 확인

저장소 최상위 폴더에서 아래 명령을 실행한다. CPU 환경에서 Python 3.12와 PyTorch 2.8.0으로 확인했다.

```bash
cd 1_AlexNet
python -m pip install -r requirements.txt
python alexnet.py check --device cpu
```

`check`는 데이터가 없어도 동작한다. 임의의 RGB 입력 한 장으로 순전파를 한 뒤 마지막에 다음 값을 출력한다.

```text
output=(1, 1000) parameters=60,965,224
```

### 데이터 준비

학습용과 테스트용 이미지는 분리한다. 폴더 이름이 정답 클래스가 된다. 아래는 두 클래스를 사용하는 예시다. 경로는 현재 폴더를 기준으로 하며 `--data`에 절대 경로를 지정해도 된다.

| 구분 | 고양이 | 강아지 |
|---|---|---|
| 학습 | `data/train/cat/001.jpg` | `data/train/dog/002.jpg` |
| 테스트 | `data/test/cat/003.jpg` | `data/test/dog/004.jpg` |

학습 폴더에 두 개 이상의 클래스를 넣는다. 이미지 확장자는 JPG, JPEG, PNG, BMP, WebP를 지원한다. 테스트할 때는 학습 시 저장한 클래스 이름과 순서를 사용한다.

### 학습

```bash
python alexnet.py train --data data/train --epochs 1 --batch-size 8 --lr 0.001 --checkpoint runs/alexnet145.pt
```

학습 데이터의 클래스 수에 맞춰 마지막 출력층의 크기를 정한다. 위 예시에서는 2개다. 마지막 에포크가 끝나면 가중치와 클래스 목록을 저장한다. 기존 파일이 있으면 다른 체크포인트 이름을 지정한다.

### 테스트

```bash
python alexnet.py test --data data/test --batch-size 8 --checkpoint runs/alexnet145.pt
```

체크포인트를 불러와 이미지 수, 평균 손실과 Top-1 정확도를 출력한다. 클래스가 6개 이상이면 Top-5 정확도도 표시한다. 테스트 시에는 중앙에서 자른 이미지 한 장만 사용한다.

### 장치 선택

| 옵션 | 실행 방식 |
|---|---|
| `--device auto` | 기본값. CUDA를 사용할 수 있으면 GPU 한 장을, 아니면 CPU를 사용한다. |
| `--device cpu` | 두 경로를 모두 CPU에서 계산한다. |
| `--device cuda` | 두 경로를 GPU 한 장에서 계산한다. |
| `--device dual` | 두 CUDA GPU에 CFG의 `gpu=0`, `gpu=1` 배치를 적용한다. |

### 원본과 실습의 차이

- [공개 학습 설정](./original/layers/layer-params-145.cfg)에는 학습 후반에 Conv1의 학습률을 0으로 바꾼 기록이 있다. 처음부터 학습하는 실습에서는 가중치에 `--lr`, 편향에 그 두 배를 적용한다.
- 실습에서는 이미지의 짧은 변을 256픽셀로 맞추고 학습 시 무작위 224×224 자르기와 좌우 반전을 적용한다. RGB 채널별로 정규화한다. 논문의 전체 ImageNet 학습 일정과 다중 크롭 평가를 재현하는 범위는 다루지 않는다.
- 데이터셋과 사전 학습 가중치는 포함하지 않는다. `layer-params-145.cfg`는 학습 규칙을 담은 텍스트 파일이다. 저장한 체크포인트는 평가용이며 옵티마이저 상태는 포함하지 않는다.

## 출처

- Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton. [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). NeurIPS 2012. 3.2절, 3.5절, 6.1절과 그림 2·3을 참고했다.
- Computer History Museum, [AlexNet-Source-Code](https://github.com/computerhistory/AlexNet-Source-Code/tree/2f8b81f76470bf873c865754ad8f4a5e0dbbeb7b). 원본 코드의 [BSD 2-Clause 라이선스](./original/LICENSE)와 각 소스의 저작권 고지를 유지했다. 논문 PDF는 별도 저작물이다.
