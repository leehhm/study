# STEP01 · 오류를 찾고 고친 과정

[실습과 실행 결과](./README.md) · [C++ 학습 목록](../README.md)

실행이 안 될 때는 **터미널에서 컴파일러를 찾는지 → 소스가 컴파일되는지 → 원하는 파일이 실행되는지 → 출력이 예상과 같은지** 순서대로 확인했다. 아래의 `main.cpp`와 `STEP1_1.cpp`는 실습할 때 사용한 로컬 파일 이름이다.

| 증상 | 먼저 확인할 곳 |
| --- | --- |
| `g++` 명령을 찾을 수 없다 | PowerShell의 PATH |
| `iostream`에 빨간 밑줄이 생긴다 | VS Code의 IntelliSense 설정 |
| `.o` 파일 생성이나 `.s` 파일 읽기에 실패한다 | 컴파일러가 사용하는 임시 경로 |
| 파일명을 바꾸자 실행이 안 된다 | 빌드 대상과 실행 대상 |
| 결과가 예상보다 10,000배 크다 | 단위와 연산자 |

## 1. PowerShell에서 g++을 찾지 못했다

```text
g++ : 'g++' 용어가 cmdlet, 함수, 스크립트 파일 또는 실행할 수 있는 프로그램 이름으로 인식되지 않습니다.
```

**확인.** 아래 두 명령 중 전체 경로로 호출한 경우에만 버전이 출력됐다. 컴파일러는 설치되어 있었지만 현재 터미널의 PATH에 실행 폴더가 없었다.

```powershell
g++ --version
& "C:\msys64\ucrt64\bin\g++.exe" --version
```

**첫 번째 시도.** Windows 사용자 PATH에 `C:\msys64\ucrt64\bin`을 추가했다. 저장된 PATH를 다시 읽은 셸에서는 성공했다. 그런데 기존 VS Code 프로세스에서 시작한 셸에는 바뀐 경로가 여전히 없었다.

**해결.** 워크스페이스의 `.vscode/settings.json`에서 새 터미널에 전달할 PATH를 지정했다. 기존 PATH가 유지되도록 뒤에 `${env:PATH}`를 붙였다. 열려 있던 터미널을 종료하고 새 터미널에서 확인했다.

```json
{
    "terminal.integrated.env.windows": {
        "PATH": "C:\\msys64\\ucrt64\\bin;${env:PATH}"
    }
}
```

```text
g++.exe (Rev9, Built by MSYS2 project) 16.2.0
```

## 2. VS Code가 iostream을 찾지 못했다

```text
Error: cannot open source file "iostream".
Please run the 'Select IntelliSense Configuration...' command to locate your system headers.
```

**확인.** 소스의 `#include <iostream>` 표기는 맞았다. UCRT64 경로를 PATH에 넣고 다음 명령을 실행하니 헤더 검사가 통과했다. 당시 PATH 설정이 없는 환경에서는 컴파일러의 전체 경로만 지정해도 검사가 실패했다.

```powershell
'#include <iostream>' | g++ -std=c++17 -x c++ -fsyntax-only -
$LASTEXITCODE
```

**해결.** VS Code C/C++ 확장 설정에서 컴파일러를 `C:/msys64/ucrt64/bin/g++.exe`로 지정하고 `cppStandard`를 `c++17`, `intelliSenseMode`를 `windows-gcc-x64`로 맞췄다. 이 환경에서는 아래 명령으로 확인한 표준 헤더 검색 경로도 `C_Cpp.default.includePath`에 추가했다.

```powershell
'' | g++ -v -E -x c++ -
```

**확인한 범위.** 실제 헤더는 `C:/msys64/ucrt64/include/c++/16.2.0/iostream`에 있었다. 명시한 경로만 사용한 검사도 종료 코드 0으로 끝났다. 편집기 경고가 남아 있다면 `Developer: Reload Window`로 다시 로드한다. 컴파일러를 업데이트하면 버전이 들어간 경로도 다시 확인한다.

## 3. 한글이 포함된 임시 경로에서 어셈블러가 실패했다

**증상.** 첫 프로그램을 빌드할 때 어셈블러 오류가 났다. 아래는 개인 경로와 임시 파일 이름을 줄인 메시지다.

```text
Fatal error: can't create ... .o: No such file or directory
Error: can't open ... .s for reading: Illegal byte sequence
```

**시도한 순서**

1. `TMPDIR`을 현재 폴더로 바꿔도 같은 오류가 났다.
2. `TEMP`와 `TMP`도 바꿨지만 작업 폴더의 전체 경로에도 한글이 포함되어 있었다. 오류 메시지에서 경로가 깨져 보였다.
3. `-c`로 출력 파일을 `main.o`라고 지정하자 이번에는 임시 어셈블리 파일 `.s`를 읽는 단계에서 실패했다.
4. `-pipe`와 `-c`를 함께 사용하고, 링크를 별도 명령으로 실행하니 성공했다.

```powershell
g++ -std=c++17 -Wall -Wextra -pipe -c main.cpp -o main.o
if ($LASTEXITCODE -ne 0) { throw "컴파일 실패" }
g++ main.o -o main.exe
if ($LASTEXITCODE -ne 0) { throw "링크 실패" }
.\main.exe
```

**왜 동작했나?** `-pipe`로 컴파일 단계 사이의 데이터를 파이프로 전달해 임시 `.s` 파일을 거치지 않았다. `-c`로 링크 전에 멈추고 현재 폴더에 상대 경로로 `main.o`를 만들었다. 다음 명령에서 이 파일을 링크해 `main.exe`를 만들었다. 실행 결과는 `Hello World`였고 종료 코드는 0이었다.

**실행과 디버깅.** 별도로 시험한 GDB에서는 프로세스 생성 중 경로가 깨지며 오류 2가 났다. 실습은 VS Code 작업으로 실행 파일을 직접 실행해 확인했다. 이 결과만으로 GDB 디버깅까지 해결됐다고 볼 수는 없다.

## 4. 파일 이름을 바꾸자 자기소개 프로그램이 실행되지 않았다

**증상.** 처음에는 `launch.json`의 실행 구성이 비어 있었다. 첫 프로그램에 맞춰 실행 설정을 만든 뒤 `main.cpp`를 `STEP1.cpp`로 바꾸고 `STEP1_1.cpp`를 작성했더니 단축키로 새 프로그램을 실행할 수 없었다.

**원인.** `tasks.json`은 여전히 `main.cpp`를 찾고 `launch.json`도 `main.exe`를 열도록 되어 있었다. `STEP1_1.cpp`를 열어도 설정에 적힌 이름은 바뀌지 않았다.

**해결.** 두 설정 파일에서 빌드와 실행 대상을 같은 활성 파일 기준으로 바꿨다.

| 대상 | 변경 전 | 변경 후 | 자기소개 파일 선택 시 |
| --- | --- | --- | --- |
| 작업 폴더 | `${workspaceFolder}` | `${fileDirname}` | 선택한 소스가 있는 폴더 |
| 소스 | `main.cpp` | `${fileBasename}` | `STEP1_1.cpp` |
| 오브젝트 | `main.o` | `${fileBasenameNoExtension}.o` | `STEP1_1.o` |
| 실행 파일 | `main.exe` | `${fileBasenameNoExtension}.exe` | `STEP1_1.exe` |

**검증.** 수정한 작업 명령으로 자기소개 네 줄이 목표와 정확히 일치했다. 로컬에서는 실행할 `.cpp` 탭을 선택하고 저장한 뒤 `Ctrl + Shift + B`를 누른다. 이 단축키는 기본 빌드 작업을 호출한다. 이번 워크스페이스에서는 컴파일 → 링크 → 실행을 순서대로 연결해 두었다.

**이전 출력이 또 보이면** 소스 파일을 저장했는지, 마지막 빌드가 성공했는지, 실행 파일 이름이 맞는지 확인한다. 소스만 수정한 뒤 기존 `.exe`를 실행하면 이전 출력이 나온다.

## 5. 예상한 160개가 1,600,000개로 출력됐다

[샘플 수 계산 코드](./03_sample_count.cpp)에는 두 번의 실수가 있었다. 처음 손으로 예측할 때는 10 ms를 초로 바꾸지 않아 160,000개라고 답했다. 10 ms가 0.01초라는 점을 확인하고 예상값을 160개로 고쳤다. 그런데 첫 프로그램의 출력은 또 달랐다.

```text
Result = 1.6e+06
```

`1.6e+06`은 1,600,000을 뜻한다. 컴파일은 성공했으므로 실제 연산을 차례대로 확인했다.

**수정 전**

```cpp
const double exact_samples = sample_rate_hz / (duration_ms/1000);
```

괄호 안은 0.01초다. 16,000을 0.01로 나누면서 값이 100배 커졌다. 1초보다 짧은 구간에서 샘플이 1초치보다 많아졌다는 점이 단서였다.

**직접 수정한 코드**

```cpp
const double exact_samples = sample_rate_hz / (1000/duration_ms);
```

이번에는 1초에 10 ms 구간이 몇 번 들어가는지 먼저 구했다. `duration_ms`가 `double`이므로 괄호 안은 실수 나눗셈이다. 16,000개를 100구간으로 나누면 한 구간에 160개다. 출력 문구도 목표에 맞추고 다시 빌드했다.

```text
Exact samples = 160
```

이 식은 구간 길이가 양수인 예제에서 사용했다. 이후 구간 길이를 입력받는다면 0 이하의 값은 계산 전에 검사한다.

## 6. 실행은 성공했지만 변수의 이름과 범위를 점검했다

[주파수 입력 프로그램](./04_sample_rate_input.cpp)에서 처음에는 예제에 있던 `int age;`를 `main()` 바깥에 선언했다. 입력과 출력은 맞았지만 `age`는 나이를 뜻하며 이 변수는 `main()` 안에서만 사용했다.

- **반영한 변경** · `main()` 안에 `int number;`를 선언해 지역 변수로 바꾸고 입력문과 출력문도 함께 수정했다.
- **검증** · 수정한 코드에 `16000`, `44100`, `48000`을 차례로 입력했다. 모두 입력한 숫자와 `Hz`가 함께 출력됐다.
- **남은 개선점** · `sample_rate_hz`라는 이름을 쓰면 숫자의 의미와 단위를 알 수 있다. 저장한 실습 파일에는 당시 직접 작성한 `number`를 그대로 두었다.
