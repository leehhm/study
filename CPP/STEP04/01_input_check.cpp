
#include <iostream> 
#include <cmath>

int main() 
{
    int sample_rate_hz;
    double duration_ms;

    std::cout << "sample_rate_hz : ";
    std::cin >> sample_rate_hz;


    std::cout << "duration_ms : ";
    std::cin >> duration_ms;

    if (sample_rate_hz <= 0 || duration_ms < 0)
    {
        std::cout << "Invalid input" << std::endl;
    }
    else
    {
        std::cout << "Valid input" << std::endl;
    }

    return 0;
}
