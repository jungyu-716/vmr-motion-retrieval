# 설치와 실행

## 실행 환경

검증 환경은 Windows의 Python 3.11, PyTorch 2.1.2, NumPy 1.24.1이다. 아래 명령은 저장소 루트에서 실행한다. PowerShell에서 가상환경을 만든 뒤 그 환경의 Python을 직접 지정하면 활성화 스크립트가 필요 없다.

```powershell
python --version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
& .\.venv\Scripts\python.exe run.py check --code-only
& .\.venv\Scripts\python.exe tools/demo_u6.py
& .\.venv\Scripts\python.exe -m pytest -q
```

GPU를 사용할 때는 PyTorch 설치 주소 끝의 `cpu`를 `cu121`로 바꾼다. `--device cuda`를 지정하면 CUDA가 필요하고, `--device auto`는 실행 환경에서 장치를 선택한다. 아래의 `python`은 준비한 환경의 Python을 뜻한다.

## 보존된 갤러리 복원

`VMR_20261027` 실행 패키지를 가지고 있는 경우 `--source`에 그 폴더를 지정한다. 원래 작업공간의 `github/VMR`에서만 아래 상대 경로를 그대로 쓸 수 있다.

```powershell
python tools/import_assets.py --source "../../submission/VMR_20261027"
python run.py check
```

가져오기 도구는 로컬 파일의 해시를 확인한다. 중단 후 같은 명령을 실행하면 해시가 일치하는 파일을 재사용한다. 전체 유효성 검사는 소스와 데이터 파일을 함께 읽는다. 소스만 검사할 때는 `python run.py check --code-only`를 사용한다.

| 경로 | 역할 | 모델 |
| --- | --- | --- |
| `assets/gallery/ann_index.npz` | 균일 pose token, IVF 중심과 소속 인덱스 | U6, D20 |
| `assets/gallery/gallery_sequences.npy` | 갤러리 순서에 맞춘 `(N, 64, 132)` 시퀀스 | U6, D20 |
| `assets/gallery/gallery_manifest.json` | 갤러리 ID 순서 및 저장된 관절 좌표 경로 | U6, D20 |
| `assets/gallery/joints/*.npy`, `assets/gallery/gallery_keys.npz`, `assets/tmr/salient_cell_index.npz` | D20 이벤트 비교용 관절과 키 캐시 | D20 |
| `assets/tmr/motion_encoder.pt`, `assets/tmr/database.pt` | 사전학습 인코더와 갤러리 임베딩 | D20, cosine |
| `references/HumanML3D/tgt_offsets.npy`, `references/HumanML3D/HumanML3D/{Mean,Std}.npy` | 기준 골격과 통계 | D20, cosine |
| `examples/*.npy` | 이전 영상에서 복원해 보존한 질의 배열 | 예제 질의 |

정확한 목록과 해시는 `RUNTIME_ASSETS.json`을 참고한다. 이 저장소에서 제공하는 공개 실행은 합성 데모와 자산 없이 동작하는 테스트까지다. 전체 검색에는 별도 갤러리와 체크포인트가 필요하다. 자산의 공개 다운로드 주소나 고정 U6·D20 캐시를 원데이터에서 전부 생성하는 스크립트는 현재 저장소에 없다. [HumanML3D](https://github.com/EricGuo5513/HumanML3D), [TMR](https://github.com/Mathux/TMR), [GVHMR](https://github.com/zju3dv/GVHMR)의 원본 자료는 각 프로젝트의 사용 조건에 따라 확보한다.

## 입력 배열의 관절 순서와 좌표

입력은 `(T, 22, 3)` 배열이며 마지막 축은 XYZ, Y는 위쪽, XZ는 수평면이다. `T`는 프레임 수로 최소 두 프레임이 필요하다. 좌우 인덱스와 골격 연결은 `references/HumanML3D/paramUtil.py:t2m_kinematic_chain`을 기준으로 한다. `tools/smpl_fk.py`도 출력의 첫 22개 SMPL 신체 관절을 이 순서로 사용한다.

| 인덱스 | 관절 | 인덱스 | 관절 |
| --- | --- | --- | --- |
| 0 | pelvis | 11 | 오른발 |
| 1 | 왼쪽 고관절 | 12 | 목 |
| 2 | 오른쪽 고관절 | 13 | 왼쪽 쇄골 |
| 3 | spine 1 | 14 | 오른쪽 쇄골 |
| 4 | 왼쪽 무릎 | 15 | 머리 |
| 5 | 오른쪽 무릎 | 16 | 왼쪽 어깨 |
| 6 | spine 2 | 17 | 오른쪽 어깨 |
| 7 | 왼쪽 발목 | 18 | 왼쪽 팔꿈치 |
| 8 | 오른쪽 발목 | 19 | 오른쪽 팔꿈치 |
| 9 | spine 3 | 20 | 왼쪽 손목 |
| 10 | 왼발 | 21 | 오른쪽 손목 |

plain NPY는 좌표 배열 자체를 담는다. 이때 기본 입력률은 20 fps이며 `--fps 30`처럼 바꿀 수 있다. 딕셔너리 NPY의 `joints`와 `fps`를 읽을 때는 파일의 `fps`가 우선한다. 검색 입력은 가장 가까운 원본 프레임을 골라 20 fps로 맞춘다. U6가 DTW를 위해 64단계로 보간하는 과정은 별도다.

## 외부 영상과 평가

RGB 영상의 GVHMR 추론은 별도 환경에서 수행한다. 이미 Cartesian joints를 내보냈으면 바로 질의로 쓸 수 있다. SMPL 파라미터만 있다면 `requirements-optional.txt`의 `smplx`와 별도 SMPL 모델 파일을 준비한다. `tools/smpl_fk.py`는 `smpl_params`, `global_orient`, `transl`, `betas`를 담은 딕셔너리 NPY를 받는다. GVHMR의 원시 체크포인트형 출력은 이 입력 형식으로 내보내야 한다. `python tools/smpl_fk.py --help`에서 인자를 확인한다.

```powershell
python run.py query --motion examples/jump.npy --model u6 --device cpu --output output/u6.json
Get-Content output/u6.json
python tools/build_database.py --help
python tools/evaluate.py --help
```

cosine의 paired 평가에는 각각 독립적으로 만든 질의·갤러리 벡터 DB와 필요시 ID 맵 JSON을 준다. 아래 DB와 맵 경로는 사용자가 준비할 파일의 예시다. `--gallery_db`를 사용하면 YAML 설정 파일을 읽지 않는다.

```powershell
python tools/evaluate.py --gallery_db assets/tmr/database.pt --query_db data/query_vectors.pt --pairs data/pairs.json --output output/cosine_eval.json
```

## 공개 전 작성자 확인

- `assets/gallery/joints/`와 `examples/`에는 원본에서 파생된 관절 좌표가 있다. `assets/tmr/`에는 가중치와 임베딩이 있다. `references/HumanML3D/`의 `.npy` 파일은 골격 통계와 정규화 값이다. 이 파일들은 Git에서 제외된다. 별도 배포 전 각 자산과 원본 영상의 공유 가능 범위를 작성자가 확인해야 한다.
- `assets/tmr/database.pt`의 메타데이터에는 DB 생성 환경 정보가 들어갈 수 있다. `output/*.json`에는 사용한 명령이나 로컬 입력 경로가 포함될 수 있다. 별도 공유할 때는 경로와 사용자 정보를 검토한다.
- PyTorch와 일부 NPY 입력은 파이썬 객체를 역직렬화한다. 자신이 만든 파일 또는 신뢰할 수 있는 출처의 파일을 사용한다.
- 최종 실험 레시피와 프로젝트 자체 코드의 공개 라이선스는 작성자가 확정한다. 코드와 실험 경로는 [코드와 알고리즘 대응](CODE_GUIDE.md)에 정리했다.
