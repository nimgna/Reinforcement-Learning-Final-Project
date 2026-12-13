# Latent PPO를 활용한 RBQ-10 보행 전력 절감

[최종 발표자료 (PPTX)](docs/최종발표자료.pptx?raw=true) · [논문 초안 (PDF)](docs/paper-draft.pdf) · [실제 로봇 주행](https://youtu.be/S5cKs-6bAck) · [시뮬레이션 비교](https://youtu.be/56lG-bLEslI)

![실측 관절 기록으로 재구성한 보행. 왼쪽은 Base DP, 오른쪽은 Latent PPO](docs/images/trot.jpg)

**평지 Trot에서 평균 배터리 전력 9.8% 절감** · 속도 명령 0.3 m/s

| Base DP (왼쪽) | Latent PPO (오른쪽) |
|:---:|:---:|
| 무작위 초기 노이즈 | PPO가 선택한 초기 노이즈 |
| **190.5 W** (7회 평균) | **171.8 W** (2회 평균) |

<p align="center">
  <img src="docs/images/rbq10.png" width="57%" alt="RBQ-10과 온보드 추론 환경">
  <img src="docs/images/onboard.png" width="39.5%" alt="RBQ-10 상단에 장착한 장비">
</p>

## ONNX 추론 확인

```bash
python -m pip install -r requirements.txt
python check.py
```
