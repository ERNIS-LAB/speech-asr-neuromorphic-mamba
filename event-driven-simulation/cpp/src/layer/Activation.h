#pragma once
#include <functional>

namespace EventNW {
    void Relu(float* input, float* ouput, size_t sz)
    {
        for (size_t i = 0; i < sz; i++)
        {
            ouput[i] = (input[i] > 0) ? input[i] : 0;
        }
    }
}