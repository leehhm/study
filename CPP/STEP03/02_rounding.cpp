#include <iostream> 
#include <cmath> // 실수를 가까운 정수로 반올림하는 함수

int main() 
{
    std::cout << std::lround(220.1) << std::endl;
    std::cout << std::lround(220.4) << std::endl;
    std::cout << std::lround(220.5) << std::endl;
    std::cout << std::lround(220.9) << std::endl;

    return 0;
}

