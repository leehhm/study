# C++ 신호처리

오디오와 센서 신호를 C++로 처리하는 프로그램을 직접 만드는 것이 목표다. Python에서 사용하던 문법과 비교하면서, 각 단계에서 실행한 코드와 오류를 해결한 과정을 함께 기록한다.

## 학습 순서

| 단계 | 주제 | 기록 |
| --- | --- | --- |
| [STEP01](./STEP01/) | 컴파일과 실행, 표준 입출력, 자료형, 오디오 샘플 수 계산 | [실습 4개와 실행 결과](./STEP01/README.md) · [오류 해결 기록](./STEP01/TROUBLESHOOTING.md) |
| [STEP02](./STEP02/) | 시간과 샘플 수를 양방향으로 변환하기 | [실습과 실행 결과](./STEP02/README.md) · [오류 해결 기록](./STEP02/TROUBLESHOOTING.md) |
| [STEP03](./STEP03/) | 정수 나눗셈, 반올림, 200개 구간의 누적 오차 | [실습 3개와 실행 결과](./STEP03/README.md) · [오류 해결 기록](./STEP03/TROUBLESHOOTING.md) |
| [STEP04](./STEP04/) | 입력값 검사와 샘플 수 계산 함수, 0 Hz와 0 ms 구분 | [실습 2개와 실행 결과](./STEP04/README.md) · [오류 해결 기록](./STEP04/TROUBLESHOOTING.md) |

## 실습 환경

Windows에서 VS Code와 MSYS2 UCRT64의 g++ 16.2.0을 사용했다. 언어 표준은 C++17이다.

## 실행 방법

각 `.cpp` 파일은 별도의 `main()`을 가진 독립 프로그램이다. PowerShell에서 실행할 소스가 있는 폴더를 열고 아래 `$name`에 확장자를 뺀 파일 이름을 지정한다. 예시는 `CPP/STEP03`에서 누적 오차를 비교한다.

```powershell
$name = "03_rounding_error"
g++ -std=c++17 -Wall -Wextra -pipe -c "$name.cpp" -o "$name.o"
if ($LASTEXITCODE -ne 0) { throw "컴파일 실패" }
g++ "$name.o" -o "$name.exe"
if ($LASTEXITCODE -ne 0) { throw "링크 실패" }
& ".\$name.exe"
```

이번 실습에서는 Windows의 한글 임시 경로 문제를 피하려고 컴파일과 링크를 분리했다. [환경 설정과 해결 과정](./STEP01/TROUBLESHOOTING.md)
