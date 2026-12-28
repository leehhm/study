#include <iostream> 

const int sample_rate_hz = 16000;
const double duration_ms = 10.0;
const double exact_samples = sample_rate_hz / (1000/duration_ms);

int main() 
{
    std::cout << "Exact samples = " << exact_samples << std::endl;
    return 0;
}