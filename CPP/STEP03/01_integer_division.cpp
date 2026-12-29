#include <iostream> 

int main() 
{
    const int sample_rate_hz = 44100;
    const int duration_ms = 	5;
    const double result_a = sample_rate_hz * duration_ms / 1000;
    const double result_b = sample_rate_hz * duration_ms / 1000.0;


    std::cout << "Sample rate = " << sample_rate_hz << " Hz" << std::endl;
    std::cout << "Duration = " << duration_ms << " ms" << std::endl;
    std::cout << "Integer division = " << result_a << std::endl;
    std::cout << "Floating-point division = " << result_b << std::endl;
    return 0;
}
