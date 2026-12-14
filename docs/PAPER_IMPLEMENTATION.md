# 논문과 구현 대응

이 문서는 *Coarse-to-Fine 3D Human Motion Retrieval from Video Using Pose Matching and Temporal Alignment*의 PDF 페이지 번호를 사용한다. 논문의 중심 문제는 영상에서 복원한 3D 자세 시퀀스로 갤러리에 있는 원본 동작을 찾는 것이다. U6는 두 단계에 서로 다른 표현을 쓴다. 균일하게 뽑은 자세로 후보를 고를 때는 시간 대응을 고정하지 않고, 후보를 다시 정렬할 때는 전체 자세 변화의 시간 순서를 DTW로 비교한다.

## 알고리즘 1과 실행 코드

| 논문 근거 | 알고리즘 단계 | 파일·함수 | 코드의 실제 동작 | 검토 결과 |
| --- | --- | --- | --- | --- |
| Method Overview, p. 5, 식 (2). Algorithm 1, p. 11, 줄 1 | 영상 복원과 질의 입력 | [`tools/smpl_fk.py`](../tools/smpl_fk.py) `main`, [`run.py`](../run.py) `load_motion` | 외부 GVHMR 결과를 SMPL FK로 변환하고 처음 22개 관절을 사용한다. CLI는 이미 복원한 `(T,22,3)`부터 시작해 가장 가까운 원본 프레임으로 20 fps를 맞춘다. | 배포 경계 차이. 영상 구간과 GVHMR 실행은 별도다. |
| Canonical Motion Normalization, pp. 5–6, 식 (3)–(6) | 초기 방향과 지면 정렬 | [`src/simlab/canonical.py`](../src/simlab/canonical.py) `canonicalize_joints`, [`src/pipeline/ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_frame_tokens` 및 `_sequence` | Y-up에서 바닥과 첫 pelvis의 XZ 원점을 맞춘다. 첫 프레임 hip/shoulder의 좌우 축으로 yaw를 구해 +Z에 맞춘 뒤 표현별로 매 프레임 pelvis를 뺀다. | 공통 이동은 실수 연산에서 상쇄된다. 첫 프레임의 방향을 구할 수 없으면 코드는 오류를 내고, 원고는 초기 유효 프레임으로 대체한다고 설명한다. |
| Uniform Sparse Pose Representation, pp. 6–7, 식 (7)–(10), Table 1 p. 8 | 희소 자세 토큰 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_frame_tokens` | 양 끝을 포함한 여섯 시점을 반올림으로 고른다. pelvis 상대 자세를 `(6,66)`으로 펼친 뒤 각 행을 정규화한다. | 구조 일치. 코드가 먼저 나누는 공통 신체 척도는 두 정규화 분모가 epsilon에 걸리지 않으면 방향에서 상쇄된다. 코드의 비정상 척도 오류와 Float32 반올림은 별도다. |
| State-Transition Temporal Representation, pp. 7–8, 식 (11)–(15) | 시퀀스 표현 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_sequence` | 입력 프레임에서 스케일링한 위치의 변화량을 계산하고, 위치와 변화량을 합쳐 정규화한 뒤 64단계로 보간한다. 보간한 행을 다시 정규화한다. 출력은 `(64,132)`다. | **동작 차이.** 원고는 위치를 먼저 보간하고, 변화 방향과 위치를 따로 정규화한 뒤 결합한다. 느린 움직임에서 시간 특징의 상대 크기가 달라질 수 있다. |
| Offline Gallery Construction 및 Spherical IVF Index, p. 8, 식 (16)–(17), Table 2 p. 12 | 갤러리 준비와 토큰 후보 | [`ivf_reference.py`](../src/event_retrieval/ivf_reference.py) `SphericalIVFFlat.fit`, [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `from_release` 및 `_token_hits` | 구면 군집 수는 64, 갤러리 구성 시 반복은 15회다. 고정 실행본은 인덱스와 시퀀스의 해시를 확인하고 읽는다. 질의 토큰마다 16개 군집을 탐색해 합친 pool에서 최대 512개 토큰을 고른다. | 초기 인덱스 값과 탐색의 의미는 일치한다. 이 저장소의 검색 명령은 복원한 갤러리를 사용한다. |
| Order-Free Pose Compatibility 및 Adaptive Candidate Completion, p. 9, 식 (18)–(21), Algorithm 1 줄 5–21 | pose coverage와 후보 보충 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_pose_compatibility`, `FinalANNDTWIndex.search` | 각 질의 자세별 최댓값을 구한 뒤 질의 자세 축에 대해 평균한다. 갤러리 전체의 coarse 점수를 계산하고, 초기 후보가 100개 미만이면 그 점수로 보충한다. | **동작 차이.** 식 (18)의 점수는 같다. 원고의 16→32→64 재탐색과 IVF pool 안에서만 점수를 계산하는 절차는 배포 코드에 없다. |
| Fine Temporal Verification, pp. 9–10, 식 (22)–(28), Algorithm 1 줄 22–26 | 제약 DTW와 순위 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_tensor_dtw`, `FinalANNDTWIndex.search` | 국소 비용은 `1 - cosine`이고, 밴드 폭은 `ceil(0.15 × 64) = 10`이다. 누적 비용이 최소인 경로를 선택한 뒤 그 길이로 나누고 작은 거리부터 정렬한다. | 같은 입력 특징에 대해 점화식과 정규화 순서가 일치한다. 동률 predecessor는 이전 행, 현재 행의 왼쪽, 대각선 순이다. |
| Computational Analysis, pp. 10–11, 식 (29)–(31), Runtime and Scalability pp. 19–21, Fig. 5 | 계산량과 시간 해석 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_token_hits`, `_pose_compatibility`, `_tensor_dtw` | 토큰 recall 진단에도 전체 토큰을 비교한다. DTW 누적 경로만 밴드로 제한하며 `einsum`은 후보별 `(64,64)` 국소 비용 전체를 계산한다. | 식 (29)의 후보 pool 전용 비용과 식 (31)의 밴드 내부 국소 비용 가정으로 현재 실행본 전체 비용을 설명할 수 없다. |
| Experimental Setup 및 Quantitative Retrieval Performance, pp. 12–13, 식 (32)–(33), Table 3, Fig. 1 | 정답 대응과 지표 | [`tools/evaluate.py`](../tools/evaluate.py) `evaluate_paired_retrieval`, [보존 평가 요약](evidence/paper_table3.json) | 공개 평가 도구는 임베딩 DB의 cosine 쌍 평가용이다. 논문 표는 작업공간의 별도 R@K·MRR 평가기에서 정답 ID와 공통 갤러리를 고정해 계산했다. | 구분 필요. 공개 CLI 실행이나 합성 예제는 Table 3의 재실행이 아니다. |
| Ablation Study, pp. 16–18, Tables 6–7, Fig. 3 | 균일 시점과 후보 수의 선택 근거 | [`ann_tensor_dtw.py`](../src/pipeline/ann_tensor_dtw.py) `_frame_tokens` 및 `search`, [`releases/u6/manifest.json`](../releases/u6/manifest.json) `fixed_method` | U6는 균일 시점과 100개 후보를 고정한다. Fig. 3에서 개발 조건 중 Uniform–RAW의 MRR은 후보 수를 늘려도 같았다. | 선택 근거는 해당 개발 비교다. Fig. 3은 전환 방향만 분리한 실험으로 해석할 수 없다. |
| Qualitative Retrieval, pp. 18–19, Table 8, Fig. 4 | 외부 질의 사례 | [`run.py`](../run.py) `search`; [`router.py`](../src/event_retrieval/router.py) `CorrectedEventRouter.search` | `--model u6`는 DTW 거리로 정렬한다. 기본 `d20`은 U6 결과를 보고 분기를 허용하는 배포 모델이다. | 보존 U6 Top-1은 Table 8과 대응한다. Fig. 4의 `D200` 표시와 이 저장소의 `d20` 실행은 각각 기록된 결과로 구분한다. |

## 검증에서 확인한 조건

- **표현 차이.** 미세한 선형 손목 움직임을 가진 64프레임 합성 입력에서는 원고 정의가 변화 방향 블록을 따로 단위화했다. 같은 입력의 보존 구현에서는 작은 변화량이 위치보다 작은 블록으로 남았다. 두 후보에 같은 DTW를 적용하면 보존 구현은 중간 자세에 멈춘 후보를, 원고 정의는 손목을 같은 방향으로 더 크게 올린 후보를 먼저 골랐다. 보간 길이가 이미 64여서 채널 정규화만으로도 순위가 달라졌다. 완전 정지 입력에서는 두 방법의 변화량 블록이 0이었다. 원고의 식 (6)만 적용하면 0보다 크고 epsilon보다 작은 벡터는 작은 비영벡터이므로, 식 (13) 아래의 설명대로 정확히 0을 만들려면 별도 마스크가 필요하다.
- **후보 차이.** 여러 자세 토큰이 같은 모션 ID에 연결되면 군집을 모두 탐색해도 질의 토큰당 상한 때문에 서로 다른 모션 ID가 부족할 수 있다. 보존 구현은 전체 점수로 보충한다. 원고 절차는 그 시점의 IVF 후보만 사용한다. 논문 Table 5의 기록에서는 보충 조건이 발생하지 않았으므로, 그 수치로 두 방식의 보충 동작이 동일하다고 볼 수 없다.
- **정량 결과의 출처.** Table 3과 Fig. 1의 값은 보존 평가 JSON과 비교했다. 평가 소스의 해시가 그 JSON에 기록된 해시와 일치하고, 평가 스크립트는 RAW 시퀀스에서 입력 프레임의 변화량을 먼저 계산한다. Table 3의 결과를 Eq. (11)–(15)의 별도 전환 방향 정의로 얻은 값으로 설명하려면 추가 평가가 필요하다. [평가 결과와 명령](evidence/paper_table3.json)

## 공개 실행 범위

CPU 합성 데모는 자세의 순서만 뒤집은 두 후보에 같은 pose coverage가 나와도 Tensor-DTW가 둘을 구분하는 예를 보여준다. `python tools/demo_u6.py --scenario temporal`로 확인할 수 있다. 논문 평가와 전체 갤러리 검색에 필요한 자산은 [설치 안내](INSTALL.md)에 정리했다.
