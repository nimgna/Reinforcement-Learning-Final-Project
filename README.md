# Latent PPO를 활용한 RBQ-10 보행 전력 절감

[최종 발표자료 (PPTX)](docs/최종발표자료.pptx?raw=true) · [프로젝트 논문 (PDF)](docs/paper-draft.pdf) · [실제 로봇 주행](https://youtu.be/S5cKs-6bAck) · [시뮬레이션 비교](https://youtu.be/56lG-bLEslI)

평지 Trot에서 0.3 m/s를 명령했을 때 평균 배터리 전력이 **9.8% 감소**

| Base DP | Latent PPO |
| ---: | ---: |
| 190.5 W (7회 평균) | 171.8 W (2회 평균) |

## ONNX 추론

```bash
python -m pip install -r requirements.txt
python policy.py base
python policy.py latent
```
