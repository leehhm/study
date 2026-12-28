#include <iostream> // 화면 출력이나 키보드 입력에 필요한 표준 입출력 기능을 사용하기 위해 헤더

int main() // C++ 프로그램이 실행될 때 시작되는 함수
{ // 파이썬은 들여쓰기로 코드범위 구분 -> C++은 중괄호로 구분
    std::cout << "Hello World" << std::endl;
    return 0; // 프로그램이 정상적으로 종료됐다는 정보를 운영체제에 전달
}


/* 
Python
111.py → Python 인터프리터 → 실행 결과

C++
main.cpp → 컴파일러(g++) → main.exe → 실행 결과 
*/

/* 
구성 요소	     의미
std	            C++ 표준 라이브러리의 이름 공간
::	            해당 이름 공간에 속한 기능을 지정
cout	        표준 출력 객체
<<	            오른쪽 값을 출력 스트림으로 전달
"Hello World"	출력할 문자열
std::endl	    줄바꿈 후 출력 버퍼 비우기
;	            문장의 끝

ex)
std::cout << "Hello World" << std::endl;
   화면에      이 문자열을       출력하고 줄바꿈
*/