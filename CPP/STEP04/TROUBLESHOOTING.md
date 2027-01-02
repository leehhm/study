# STEP04 · 입력 경계와 함수 오류를 고친 과정

[실습 결과](./README.md) · [입력 검사](./01_input_check.cpp) · [샘플 수 계산](./02_samples_for_ms.cpp)

## 1. 0 Hz는 통과하고 0 ms는 거부됐다

**증상** · 16,000 Hz와 10 ms를 넣으면 정상으로 판정했다. 음수도 거부했다. 그런데 값 하나만 0으로 바꾸자 두 경우 모두 예상과 반대였다.

| 입력 | 수정 전 | 수정 후 |
| --- | --- | --- |
| 0 Hz, 10 ms | Valid input | Invalid input |
| 16,000 Hz, 0 ms | Invalid input | Valid input |

**원인과 수정** · [01_input_check.cpp 17행](./01_input_check.cpp#L17)에서 0을 포함해야 하는 쪽이 바뀌어 있었다.

```diff
- if (sample_rate_hz < 0 || duration_ms <= 0)
+ if (sample_rate_hz <= 0 || duration_ms < 0)
```

주파수는 양수여야 한다. 시간은 음수일 때만 거부한다. 두 입력 중 한쪽에만 0을 넣고 다른 쪽을 유효하게 두면 각각의 조건이 올바른지 따로 확인할 수 있다.

## 2. VS Code에서 빌드 단축키를 누르면 실행이 멈췄다

**증상** · `Ctrl + Shift + B`를 눌렀을 때 `No instance`로 시작하는 메시지가 나타났다. PowerShell에서 직접 빌드한 실행 파일은 두 숫자를 정상적으로 읽었다.

**확인 과정** · 설치된 VS Code에서 `No instance is currently running`은 이미 실행 중으로 판단한 작업을 다시 실행할 때, 선택할 터미널이 없는 경우에 표시되는 문구였다. 당시 메시지 전체와 작업 로그가 남지 않아 정확한 발생 원인까지 확정하지는 못했다.

**변경과 검증** · 로컬 VS Code에서 폴더 생성, 컴파일, 링크, 실행을 별도 작업으로 연결하던 구성을 하나의 터미널 작업으로 합쳤다. 컴파일이나 링크가 실패하면 바로 중단한다.

1. 터미널에 `16000`, `10`을 차례로 입력해 `Valid input`을 확인했다.
2. 임시 복사본에 문법 오류를 넣어 컴파일이 실패하면 이전 실행 파일이 실행되지 않는지 확인했다.
3. VS Code 창을 다시 로드한 뒤 단축키로 실행되는 것을 확인했다.

개인 PC의 `.vscode` 설정은 저장소에서 제외했다. 다른 환경에서는 [PowerShell 실행 방법](../README.md#실행-방법)을 사용할 수 있다.

## 3. 함수 이름을 찾지 못했다

[02_samples_for_ms.cpp](./02_samples_for_ms.cpp)의 첫 버전은 `main()`에서 함수를 먼저 호출하고, 그 아래에 함수를 정의했다. 아래 오류의 줄 번호는 수정 당시 기준이다.

```text
02_samples_for_ms.cpp:22:22: error: 'samples_for_ms' was not declared in this scope
```

컴파일러가 호출문을 읽을 때 함수의 선언을 볼 수 없었다. 함수 정의를 `main()` 앞으로 옮겼다. 함수 정의를 아래에 두고 싶다면 호출보다 앞에 함수 선언을 따로 둘 수도 있다.

## 4. 함수 정의의 매개변수에 자료형이 빠졌다

위치를 옮기고 다시 컴파일하자 7행에서 다음 진단이 나왔다.

```text
error: expression list treated as compound expression in initializer [-fpermissive]
```

함수 바깥에 같은 이름의 변수를 선언해도 매개변수의 자료형이 자동으로 정해지지 않는다. 함수 정의에서 두 매개변수의 자료형을 각각 명시했다.

```diff
- double samples_for_ms(sample_rate_hz, duration_ms)
+ double samples_for_ms(int sample_rate_hz, double duration_ms)
```

함수를 호출할 때는 기존처럼 변수 이름만 전달했다. 현재 코드의 전역 입력 변수와 함수 매개변수는 이름이 같아도 서로 다른 변수다. 전역 입력 변수는 `main()` 안으로 옮겨도 된다.

## 5. 화면에 출력했지만 반환값이 없었다

함수의 반환형은 `double`인데 함수 내부에서 `std::cout`으로 출력만 했다. 반환값 누락을 오류로 다루는 `-Werror=return-type` 옵션을 켜고 확인했을 때 닫는 중괄호에서 다음 진단이 나왔다.

```text
error: no return statement in function returning non-void
```

수정할 곳은 닫는 중괄호보다 위에 있는 [계산문](./02_samples_for_ms.cpp#L10)이었다.

```diff
- std::cout << sample_rate_hz * duration_ms / 1000.0 << std::endl;
+ return sample_rate_hz * duration_ms / 1000.0;
```

이제 계산 함수가 값을 돌려주고, [호출한 곳](./02_samples_for_ms.cpp#L29)에서 그 값을 한 번만 출력한다. 다시 빌드해 44,100 Hz와 5 ms에서는 `220.5`, 16,000 Hz와 0 ms에서는 `0`을 확인했다. 잘못된 입력에는 함수를 호출하지 않고 `Invalid input`을 출력한다.
