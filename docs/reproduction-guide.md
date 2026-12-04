# 다른 PC에서 연구 이어가기

## recall_v2 결과 다시 계산

저장소를 클론한 뒤 루트에서 Python 3로 실행한다. GPU, 가중치, 원본 영상, 별도 Python 패키지가 필요 없다.

```text
python scripts/replay_recall_v2.py
```

출력에는 합산·영상별 IoU 0.30·0.50 결과와 공통 검출 점수 0.15·0.20·0.25 결과가 포함된다. IoU 0.30과 사진에서 정한 점수를 사용하면 작은 수영자 적중은 공개 SSPNet 188/277, recall_v2 201/277이다. 오탐 수는 각각 278개와 221개다.

- [39프레임의 확정 주석](results/recall-v2/ground-truth.json)은 정답 박스 836개와 불확실 영역 129개를 보존한다.
- [저장 예측](results/recall-v2/sample-predictions.json)은 채점 표본에 해당하는 점수 0.15 이상의 예측만 원래 순서로 보존한다. 각 영상의 전체 프레임 예측 파일 SHA-256도 기록했다.
- [영상 명세](results/recall-v2/suite.json)와 [고정 조건](results/recall-v2/locked-protocol.json)은 원본 영상·가중치·정답의 해시를 기록한다.

이 명령으로 [영상 검증 문서](research/recall-v2-video-evaluation.md)의 채점을 재현할 수 있다. 전체 1,976프레임 탐지를 다시 실행하려면 원본 영상, GPU 환경과 평가에 사용한 가중치가 필요하다.

## 익수·부표 결과 확인

[상태 점수별 집계](results/lifeguard/drowning-holdout-thresholds.csv)에서 익수 적중·정상 오탐·미매칭 표시를 대조한다. CSV의 `precision_on_matched_alerts`는 주석과 매칭된 표시만 분모에 넣는다. 연구 문서에 보고한 전체 정밀도를 구할 때는 미매칭 표시도 분모에 넣는다.

[시간 이력 비교](results/lifeguard/drowning-visible-history.csv)에는 정답 박스를 입력한 상태 판별 결과가 있다. [부표 경보 기록](results/lifeguard/boundary-events.json)에는 사례 영상을 기준으로 관측한 접근 주의·이탈 경보 시각과 육안 판독 범위가 있다.

## 기존 가중치로 추론하거나 학습 계속하기

GPU 환경과 해변·SeaDronesSee 재실행 경로는 [실험 실행 안내](experiment-guide.md)에 있다. 원본 배포처는 [외부 자료 출처](../THIRD_PARTY_NOTICES.md)에 정리했다. 데이터는 실험에 기록된 배포 버전과 해시를 사용한다.

기존 연구의 가중치와 로컬 재현 자료는 연구자가 관리하는 비공개 보관본에서 확보한다. 익수·부표 실험 일부는 별도로 확보한 사례 원본과 외부 모델 입력이 필요하다.
