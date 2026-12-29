#include <iostream> 

int main() 
{
    const int sample_rate_hz = 16000;
    const double duration_ms = 	20.0;
    const double exact_samples = sample_rate_hz / (1000/duration_ms);
    const double restored_ms = exact_samples * 1000 / sample_rate_hz;


    std::cout << "Sample rate = " << sample_rate_hz << " Hz" << std::endl;
    std::cout << "Duration = " << duration_ms << " ms" << std::endl;
    std::cout << "Exact samples = " << exact_samples << std::endl;
    std::cout << "Restored duration = " << restored_ms << " ms" << std::endl;
    return 0;
}
