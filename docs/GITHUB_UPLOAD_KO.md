# GitHub 업로드

## 업로드할 폴더

`github/VMR`이 저장소 루트다. 이 폴더 안의 소스와 안내 문서가 GitHub에 올라간다. 로컬 실행에 사용하는 `assets`와 예제 NPY, 영상, 발표자료는 `.gitignore`에 등록되어 있다. 전체 작업공간을 저장소로 선택하면 별도로 보관한 자료까지 섞일 수 있으므로 `VMR` 폴더를 선택한다.

## GitHub Desktop으로 올리기

1. GitHub Desktop을 설치하고 본인 GitHub 계정으로 로그인한다.
2. `File > Add local repository`에서 `github/VMR` 폴더를 선택한다.
3. 변경 목록을 확인하고 Summary에 `Initial VMR source release`를 입력해 `Commit to main`을 누른다.
4. `Publish repository`를 선택하고 저장소 이름을 `vmr-motion-retrieval`로 입력한다.
5. 개인 저장소는 `Keep this code private`를 유지하고, 공개 저장소는 해당 선택을 해제한다.
6. `Publish repository`를 눌러 업로드한다. 생성된 웹 주소에서 README와 `src`, `tools`, `tests`를 확인한다.

GitHub Desktop 다운로드와 기존 로컬 저장소 공개 방법은 [GitHub 공식 문서](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop)를 참고한다.

## PowerShell로 올리기

GitHub의 [새 저장소 만들기](https://github.com/new)에서 저장소 이름과 공개 범위를 선택한다. 이 로컬 폴더에 README, `.gitignore`, 라이선스 안내가 이미 있으므로 서버의 초기 파일 추가 옵션을 끈 상태로 빈 저장소를 만든다.

PowerShell에서 `github/VMR` 폴더로 이동하고 아래 명령을 실행한다. `YOUR_ACCOUNT`와 이메일은 본인 정보로 바꾼다. 로컬 Git 저장소가 이미 준비되어 있으면 `git init`은 생략할 수 있다.

```powershell
git init -b main
git config user.name "YOUR_ACCOUNT"
git config user.email "YOUR_COMMIT_EMAIL"
git status --short
git add .
git diff --cached --stat
git commit -m "Initial VMR source release"
git remote add origin https://github.com/YOUR_ACCOUNT/vmr-motion-retrieval.git
git push -u origin main
```

로그인이 요청되면 Git의 브라우저 인증 절차를 따른다. 원격 주소가 이미 등록된 경우 `git remote -v`로 확인하고, 필요하면 `git remote set-url origin 새주소`로 수정한다.

GitHub에 기존 로컬 코드를 가져오는 명령은 [공식 안내](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)를 참고한다.

## 업로드 파일 확인

```powershell
git ls-files
git ls-files assets examples
git status --short
```

현재 폴더는 로컬 실행용 자산을 복원해도 `.gitignore`가 적용되도록 구성되어 있다. `git ls-files assets examples`의 출력은 비어 있어야 한다. 실행용 데이터의 배포를 결정할 때는 각 데이터와 가중치의 접근·사용 조건을 확인하고 별도 배포 경로를 마련한다.

GitHub의 일반 저장소는 파일 하나가 100 MiB를 넘으면 업로드를 차단한다. 현재의 소스 목록과 로컬 실행 자산 분리 구조를 유지하면 큰 갤러리 배열이 커밋에 들어가는 문제를 방지할 수 있다. [GitHub 파일 크기 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## 채용 제출용 링크

제3자 코드의 기존 라이선스는 보존되어 있다. 프로젝트 자체 코드의 공개 라이선스는 작성자가 선택한다. 이 준비본에는 새로운 프로젝트 라이선스를 부여하지 않았다.

업로드 후 공개 저장소의 README와 Actions 탭을 확인하고, 이력서에는 저장소 주소를 넣는다. GitHub 저장소 설명에는 아래 문장을 사용할 수 있다.

> Video-based 3D motion retrieval using spherical IVF for pose matching and Tensor-DTW for temporal reranking. Includes a CPU demo using synthetic joint sequences.
