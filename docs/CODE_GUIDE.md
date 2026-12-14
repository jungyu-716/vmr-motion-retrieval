# 코드와 알고리즘 대응

논문 절·수식·그림을 기준으로 코드를 찾으려면 [논문과 구현 대응](PAPER_IMPLEMENTATION.md)을 참고한다.

## 입력과 전처리

`run.py:load_motion`은 `float32[T, 22, 3]` 관절 배열을 20 fps로 맞춘다. 축은 시간, HumanML3D 순서의 신체 관절, XYZ 좌표다. Y가 위쪽이고 XZ가 수평면이다. shape 검사로 관절 순서와 축 방향까지 판별할 수 없으므로 입력을 만든 쪽에서 보장해야 한다. 자세한 순서와 FPS 규칙은 [설치와 실행](INSTALL.md)의 입력 절을 참고한다.

`src/simlab/canonical.py:canonicalize_joints`는 전체 클립에서 가장 낮은 Y를 0으로 옮기고, 첫 프레임 pelvis의 XZ 이동량을 빼고, 첫 프레임의 양쪽 골반과 어깨로 정한 전방을 +Z에 맞춘다. U6에서는 이후 매 프레임 pelvis 좌표를 빼므로 전역 이동은 기술자에서 빠진다. D20의 동적 이벤트 경로는 별도로 root 특징을 계산한다.

## U6에서 후보 선정과 순위 계산

`src/pipeline/ann_tensor_dtw.py:FinalANNDTWIndex.search`가 다음 순서로 실행된다.

1. `_frame_tokens`가 정규화된 시간의 양 끝을 포함해 균일한 여섯 시점을 고른다. 각 프레임의 pelvis 상대 좌표와 신체 크기 정규화를 거쳐 `(6, 66)` 토큰을 만든다. 짧은 시퀀스는 반올림으로 같은 프레임이 선택될 수 있다.
2. `_token_hits`가 토큰마다 64개 구면 군집 중 16개를 검색한다. 군집 안에서 최대 512개 토큰을 찾고, 토큰 인덱스를 갤러리 모션 인덱스로 바꾼다.
3. 질의 프레임마다 각 갤러리 모션의 가장 유사한 프레임을 고른 뒤 평균해 후보 점수를 계산한다. 후보가 100개보다 적으면 전체 갤러리의 이 점수로 보충한다. 현재 구현은 이 coarse 점수를 전체 갤러리에서 계산하며, 진단용 token recall 계산에도 전체 토큰 비교를 사용한다. IVF 단계만 보고 전체 검색 비용을 추정하면 안 된다.
4. `_sequence`는 pelvis 상대 위치와 입력 시간축의 `np.gradient(..., axis=0)`를 각각 66차원으로 펼친다. 이 변화량은 프레임 간 단위이며 초당 속도로 변환하지 않는다. 신체 크기를 정규화한 좌표에서 계산하고, 두 채널을 합친 132차원 행을 L2 정규화한다. 64단계 선형 보간 뒤 행을 다시 정규화한다.
5. `_tensor_dtw`는 질의 `(64, 132)`와 후보 묶음 `(B, 64, 132)`를 비교한다. 국소 비용은 `1 - cosine`이다. 폭은 `ceil(64 × 0.15)`이며 허용 경로 중 누적 비용이 최소인 경로를 고른 다음 그 경로 길이로 나눠 순위를 정한다. Float32 반올림으로 자기 거리에는 아주 작은 음수가 나올 수 있다.

이 저장소는 보존된 인덱스와 시퀀스 캐시를 읽는다. U6는 검색용 신경망을 학습하지 않는다. IVF 중심은 갤러리 토큰에서 계산한 인덱스 상태다.

### 구현 버전과 원고의 대응

원고의 보간·변화 방향 정규화와 adaptive IVF 절차는 보존 실행본의 구현과 차이가 있다. 이 저장소의 U6는 보존된 갤러리 및 평가에 대응하는 RAW 기술자와 보충 방식으로 검색한다. 수식과 실제 함수의 대응, 계산 비용 및 평가 경계는 [논문과 구현 대응](PAPER_IMPLEMENTATION.md)에서 확인할 수 있다.

## D20에서 이벤트 경로 선택

`src/event_retrieval/router.py:CorrectedEventRouter.search`는 먼저 U6를 실행한다. 내부 salient 키가 차지하는 시간 범위와 적응형 보간 오차 목표 충족 여부로 경로를 결정한다. 내부 키의 범위가 짧으면 위치 coverage, 범위가 넓고 적응형 목표를 만족하면 동적 이벤트 경로가 후보가 된다. CLI의 고정 설정은 이벤트 경로 후보가 있고 U6 Top-1 거리가 `0.02` 이상일 때만 해당 head를 사용한다. 동적 이벤트의 후보 생성에는 TMR cosine과 pose ANN이 들어간다. 레거시 margin 계산은 `M` 접두사가 붙은 좌우 반전 ID와 원본 ID를 같은 그룹으로 보며, 반환된 검색 ID는 서로 구분된다.

`src/event_retrieval/selected_keys.py`의 bottleneck 선택과 `src/pipeline/salient_poses.py`의 구간 제곱 오차 합산 선택은 별도다. 뒤의 구현은 `src/simlab/keyframes.py`의 기존 비교 경로에서 사용된다. 최종 U6는 균일 시점을 사용한다.

## TMR cosine과 평가

`src/pipeline/humanml3d_adapter.py:extract_tmr_features`는 재표본화 뒤 HumanML3D 기준 골격으로 맞추고 263차원 특징을 만든다. 결과는 `(T-1, 263)`이다. Root 움직임과 높이, 관절 위치와 회전, 국소 관절 변화량, 발 접촉을 묶고 Mean/Std로 정규화한다. `src/modules/motion_encoder.py:MotionEncoder.encode`가 사전학습 Transformer의 첫 토큰에서 256차원 임베딩을 읽고, `src/pipeline/retrieval.py:MotionDatabase.search`가 cosine 순위를 계산한다. `tools/build_database.py`는 같은 종류의 HumanML3D 특징과 split ID를 받아 이 baseline의 갤러리 임베딩을 저장한다.

`tools/evaluate.py:evaluate_paired_retrieval`은 질의 임베딩 DB와 갤러리 임베딩 DB를 비교한다. `--pairs`에 `{"query_id": "gallery_id"}` 형태의 맵을 주면 단일 정답의 1부터 시작하는 순위를 찾는다. 정답 맵이 없으면 동일 ID를 정답으로 본다. 누락된 질의 또는 정답 ID는 JSON에 기록되고 R@K, 평균 및 중앙 순위의 분모에서 제외된다. `--identity_check`는 갤러리 재사용 진단이다.

### 연구 평가 기록

U6가 논문의 exact-instance 정량 주 방법이며 D20은 별도 후속 분기를 사용하는 배포 경로다. [Table 3 평가 근거](evidence/paper_table3.json)에 U6와 TMR의 공통 평가 조건, 실행 명령, 코드 해시를 남겼다. 논문 홀드아웃을 재실행하려면 보존 split, 정답 및 제외 규칙, 원래 평가 스크립트와 해당 입력이 필요하다.
