#include <iostream> 
#include <cmath>

int sample_rate_hz;
double duration_ms;

double samples_for_ms(int sample_rate_hz,double duration_ms)
{

    return sample_rate_hz * duration_ms / 1000.0;

}

int main() 
{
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
        std::cout << samples_for_ms(sample_rate_hz,duration_ms) << std::endl;
    }

    return 0;
}