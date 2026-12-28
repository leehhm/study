# STEP01 · C++ 입출력과 오디오 샘플 수

**16,000 Hz 오디오의 10 ms 구간에는 한 채널당 샘플이 몇 개 들어올까?** 계산 결과를 예측하고 C++ 프로그램의 출력과 비교했다. 처음 실행했을 때는 예상한 160개 대신 1,600,000개가 나왔다. [원인과 수정 과정](./TROUBLESHOOTING.md#5-예상한-160개가-1600000개로-출력됐다)을 기록했다.

[전체 학습 목록](../README.md) · [오류 해결 기록](./TROUBLESHOOTING.md)

## 1. 학습 목표

- 소스 코드를 수정한 뒤 다시 컴파일하고 실행한다.
- `std::cout`으로 문자열과 숫자를 출력하고 `std::cin`으로 정수를 입력받는다.
- 정수와 실수를 구분하고, 바뀌지 않는 설정값에 `const`를 사용한다.

## 2. 실행한 프로그램

| 코드 | 확인한 내용 | 실제 결과 |
| --- | --- | --- |
| [01 · 첫 프로그램](./01_hello_world.cpp) | `main()`에서 한 줄 출력 | `Hello World` |
| [02 · 자기소개](./02_self_introduction.cpp) | `std::endl`로 네 줄 구분 | 네 줄의 내용과 순서가 예상과 일치 |
| [03 · 샘플 수](./03_sample_count.cpp) | 16,000 Hz, 10 ms, 한 채널 | `Exact samples = 160` |
| [04 · 주파수 입력](./04_sample_rate_input.cpp) | 입력받은 정수에 단위 붙이기 | 16,000 / 44,100 / 48,000 Hz 모두 확인 |

### 자기소개 출력

```text
Hello C++
Name : Hyeonmin
Major : Artificial Intelligence
Goal : Signal Processing AI Engineer
```

### 샘플 수 계산

`sample_rate_hz`는 1초 동안 한 채널에서 얻는 샘플 수다. `duration_ms`는 밀리초 단위의 구간 길이다. 1초에 10 ms 구간이 100번 들어가므로 한 구간에는 16,000 ÷ 100 = 160개가 들어간다.

```text
Exact samples = 160
```

### 키보드 입력

```text
Enter sample rate (Hz): 44100
Sample rate = 44100 Hz
```

첫 줄의 `44100`은 키보드로 입력한 값이다. `std::cin >> number`가 정수를 읽고 그다음 줄에서 같은 값을 출력한다.

## 3. Python과 비교한 핵심 개념

| 개념 | Python | C++ |
| --- | --- | --- |
| 정수 입력 | `number = int(input())` | `int number;` 선언 후 `std::cin >> number;` |
| 한 줄 출력 | `print(number)` | `std::cout << number << std::endl;` |
| 코드 범위 | 들여쓰기 | 중괄호 `{ }` |
| 한 줄 주석 | `#` | `//` |
| 값 변경 제한 | 상수 이름을 대문자로 쓰는 관례가 있다 | `const`로 선언하면 초기화 후 재대입할 수 없다 |

- `#include <iostream>`은 표준 입출력 기능을 사용하기 위한 헤더를 포함한다. `std::endl`은 줄을 바꾸고 출력 버퍼를 비운다.
- `int`는 주파수처럼 이번 실습에서 정수로 다루는 값에 사용했다. `double`은 2.5 ms처럼 소수 부분이 있는 값도 표현한다.
- `const` 변수의 초깃값을 소스에서 바꾸고 다시 컴파일하면 새 프로그램이 그 값을 사용한다. 실행 중 같은 변수에 새 값을 대입하는 코드는 컴파일 오류가 난다.
- `return 0;`은 운영체제에 정상 종료를 알린다. 터미널에 0을 출력하는 문장은 아니다.

## 실행 방법

PowerShell에서 이 `STEP01` 폴더를 열고 `g++ --version`으로 컴파일러를 확인한다. 아래 예시는 컴파일과 링크 중 하나라도 실패하면 그 단계에서 멈춘다.

```powershell
$name = "03_sample_count"
g++ -std=c++17 -Wall -Wextra -pipe -c "$name.cpp" -o "$name.o"
if ($LASTEXITCODE -ne 0) { throw "컴파일 실패" }
g++ "$name.o" -o "$name.exe"
if ($LASTEXITCODE -ne 0) { throw "링크 실패" }
& ".\$name.exe"
```

다른 예제를 실행하려면 `$name`에 확장자를 제외한 파일 이름을 넣는다. `04_sample_rate_input`은 실행 후 숫자를 입력하고 Enter를 누른다. 개인 PC의 VS Code 설정은 저장소에서 제외했다.

## 4. 학습 회고

처음에는 편집 중인 파일을 바꾸면 실행 대상도 자동으로 바뀐다고 생각하기 쉽다. 이번 실습에서는 VS Code가 어떤 소스 파일을 컴파일하고 어떤 실행 파일을 여는지 따로 확인했다. 또 컴파일에 성공한 샘플 계산 코드도 예상값과 대조해야 연산 실수를 찾을 수 있었다.

**혼자 다시 풀 문제** · 주파수를 입력받고 0 이하라면 안내 문구를, 양수라면 입력한 값과 `Hz`를 출력해 보자.
