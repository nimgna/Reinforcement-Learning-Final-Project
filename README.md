# Reinforcement-Learning-Final-Project

**RBQ-10 사족보행 로봇의 전력 절감을 위한 Latent PPO**

같은 Trot 보행에서 디퓨전의 초기 노이즈를 선택하는 방식이 달라지면 12개 관절의 목표각이 어떻게 바뀔까? 이 저장소는 실기 실험에 사용한 ONNX 모델 두 개와 CPU에서 두 정책을 비교하는 코드를 제공한다.

| 정책 | 초기 노이즈 `w` | 보행 생성 |
| --- | --- | --- |
| Base DP | 매 스텝 표준정규분포에서 샘플링 | Diffusion Policy v2 |
| Latent PPO | 최근 관측 8개를 입력받은 PPO 정책이 생성 | 동일한 Diffusion Policy v2 |

## 실행

Python 3.10.12와 ONNX Runtime CPU 환경에서 검증했다. 로봇, GPU, Isaac Lab 없이 실행할 수 있다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

`base PASS`와 `latent PASS`가 출력되면 두 경로의 첫 목표각 12개가 PyTorch 기준값과 허용 오차 0.0001 rad 이내에서 일치한다. 검증에 사용한 입력은 기본 자세, 속도 명령 0.6 m/s, 난수 시드 0이다. 이 검사는 추론 결과만 확인하며 보행 성능과 소비 전력은 별도 실험으로 평가한다.

## 추론 경로

1. `policy.py`가 각속도, 몸체 좌표계의 중력 방향, 속도 명령, 기본 자세 대비 관절각, 관절 속도, 이전 행동을 45개 값으로 묶는다. 첫 스텝에는 같은 관측을 8번 채운다.
2. Latent PPO는 `models/latent_policy.onnx`로 관측 이력 `[1, 8, 45]`을 초기 노이즈 `[1, 4, 12]`로 변환한다. 실기 설정에 맞춰 전진 명령이 0.2 m/s 미만이면 Base DP로 전환한다. 학습 범위는 0.2~1.0 m/s다.
3. `models/policy_cfg2.onnx`는 관측 이력, 초기 노이즈, Trot 조건 벡터와 마스크를 입력받는다. DDIM 5단계와 CFG 2.0을 거쳐 4스텝의 행동을 생성한다.
4. 첫 스텝의 12개 행동으로 목표각 `q_ref = q_default + 0.25 × action`을 계산한다. 제어 주기는 20 ms다. 관절 순서와 기본 자세, PD 게인은 `models/deploy.json`에 있다.

```python
import numpy as np
from policy import TrotPolicy

policy = TrotPolicy(mode="latent", seed=0)  # "base"로 바꾸면 Base DP
q_ref = policy.step(
    gyro=np.zeros(3), quat=[1, 0, 0, 0],  # 쿼터니언 순서는 w, x, y, z
    q=policy.q0, dq=np.zeros(12), cmd=[0.6, 0, 0],
)
print(q_ref)  # 12개 관절의 목표각 (rad)
```

연속 관측에는 같은 인스턴스를 사용하고 새 에피소드가 시작되면 `policy.reset()`을 호출한다. 이 코드는 로봇에 명령을 전송하지 않는다.

## 학습 목표

PPO 교사의 보행 데이터를 모방해 Diffusion Policy를 학습했다. 이후 디퓨전 가중치를 고정하고 Trot 보행과 속도 추종을 유지하면서 예측 배터리 전력을 줄이도록 Latent PPO를 학습했다. 전력 모델은 실측 데이터에서 다음 식의 계수를 추정했다.

$$
\hat{P}_{\mathrm{bat}} = c_0 + c_1 \sum_{j=1}^{12} \tau_j^2 + c_2 \sum_{j=1}^{12} \max(\tau_j \dot q_j, 0)
$$

토크 제곱합은 모터와 드라이버의 손실을, 마지막 항은 관절이 양의 일을 할 때의 기계 출력을 반영한다. 이 식은 학습 중 보상 계산에 쓰이며 ONNX 추론에는 필요하지 않다.
