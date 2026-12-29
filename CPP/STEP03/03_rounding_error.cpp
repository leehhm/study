#include <iostream> 
#include <cmath>

int main() 
{
    const int sample_rate = 44100;
    const double exact_samples = 220.5;
    const int blocks = 200;
    const long method_a = std::lround(exact_samples) * 200;
    const long method_b = (220 + 221) * 100;


    const double expected_samples = exact_samples * blocks;
    const double error_a_ms = (method_a - expected_samples) * 1000.0 / sample_rate;
    const double error_b_ms = (method_b - expected_samples) * 1000.0 / sample_rate;

    std::cout << "Method A = " << method_a << " samples" << std::endl;
    std::cout << "Method B = " << method_b << " samples" << std::endl;
    std::cout << "Method A error = " << error_a_ms << " ms" << std::endl;
    std::cout << "Method B error = " << error_b_ms << " ms" << std::endl;
    return 0;
}
