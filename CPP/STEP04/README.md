# STEP04 · 0 Hz와 0 ms를 다르게 처리하는 이유

[전체 학습 목록](../README.md) · [입력 검사 코드](./01_input_check.cpp) · [샘플 수 계산 코드](./02_samples_for_ms.cpp) · [오류 해결 기록](./TROUBLESHOOTING.md)

**주파수가 0 Hz라면 입력 오류이고, 측정 시간이 0 ms라면 샘플 수는 0개다.** 두 경우를 구분하기 위해 먼저 입력을 검사하고, 조건을 통과한 값으로만 샘플 수를 계산했다.

## 1. 입력 검사

[첫 번째 프로그램](./01_input_check.cpp#L17-L24)은 `std::cin`으로 정수형 주파수와 실수형 시간을 차례로 읽는다. 다음 조건 중 하나라도 참이면 `Invalid input`을 출력한다.

```cpp
if (sample_rate_hz <= 0 || duration_ms < 0)
```

| 입력 | 유효한 범위 | 0을 입력했을 때 |
| --- | --- | --- |
| 샘플링 주파수(Hz) | 0보다 큰 정수 | 거부 |
| 측정 시간(ms) | 0 이상의 실수 | 허용 |

Python의 `or`에 해당하는 C++ 연산자는 `||`다. 처음에는 두 비교 연산자의 위치를 바꿔 썼다. 양수와 음수만 시험했을 때는 드러나지 않던 오류를 [두 가지 0 입력](./TROUBLESHOOTING.md)으로 발견했다.

## 2. 계산을 함수로 분리하기

[두 번째 프로그램](./02_samples_for_ms.cpp)은 입력과 출력을 `main()`에서 처리한다. 입력이 유효하면 [계산 함수](./02_samples_for_ms.cpp#L7-L12)에 주파수와 시간을 넘긴다.

```cpp
double samples_for_ms(int sample_rate_hz, double duration_ms)
{
    return sample_rate_hz * duration_ms / 1000.0;
}
```

- **정의**에서 첫 번째 `double`은 결과의 자료형이다. 괄호 안의 `int`와 `double`은 각각 함수가 받을 값의 자료형이다.
- **호출**할 때는 [29행](./02_samples_for_ms.cpp#L29)처럼 `samples_for_ms(sample_rate_hz, duration_ms)`에 값만 전달한다.
- **반환**에는 Python과 같은 `return`을 쓴다. 호출한 쪽에서 결과를 출력하거나 다른 계산에 다시 사용할 수 있다.

44,100 Hz에서 5 ms를 입력하면 계산값은 220.5다. 이 단계에서는 소수 부분을 유지한다. 실제로 몇 개의 샘플을 읽을지는 [STEP03의 반올림 실험](../STEP03/README.md)에서 비교했다.

## 3. 실행 결과

두 프로그램을 각각 컴파일하고 같은 입력 7쌍을 넣었다. 표에는 각 프로그램의 마지막 출력만 적었다. **총 14건이 예상과 일치했다.**

| 주파수(Hz) | 시간(ms) | 01 입력 검사 | 02 샘플 수 계산 |
| ---: | ---: | --- | --- |
| 16,000 | 10 | Valid input | 160 |
| 44,100 | 5 | Valid input | 220.5 |
| 16,000 | 2.5 | Valid input | 40 |
| 16,000 | **0** | Valid input | **0** |
| **0** | 10 | Invalid input | Invalid input |
| −100 | 10 | Invalid input | Invalid input |
| 16,000 | −1 | Invalid input | Invalid input |

### 직접 실행하기

PowerShell에서 이 폴더를 열고 [실행 방법](../README.md#실행-방법)의 `$name`에 `"01_input_check"` 또는 `"02_samples_for_ms"`를 지정한다. 주파수를 입력하고 Enter를 누른 뒤 시간을 입력한다. 두 번째 프로그램은 결과를 숫자로만 출력한다.

```text
sample_rate_hz : 16000
duration_ms : 0
0
```

## 4. 학습 회고

조건을 검사할 때는 양수와 음수 사이에 있는 0을 따로 시험해야 `<`와 `<=`가 뒤바뀐 실수를 찾을 수 있다. 함수를 만들 때는 입력으로 받는 값, 계산해서 돌려줄 값, 화면에 출력할 위치를 나누어 생각하니 역할이 분명해졌다.

현재 두 프로그램은 숫자가 입력된다고 가정한다. 문자 입력이나 입력 중단을 처리하려면 값의 범위를 비교하기 전에 `std::cin`이 입력을 성공적으로 읽었는지 확인해야 한다.
