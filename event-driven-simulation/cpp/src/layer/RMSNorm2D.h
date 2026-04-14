#pragma once
#include <functional>
#include <math.h>

#include "BaseLayer.h"

#define EPSILON_RMS 1e-5f
namespace EventNW
{
    class RMSNorm2D : public BaseLayer
    {
    public:
        RMSNorm2D(int size1, int size2, float *weight, float *scratch)
            : size1(size1), size2(size2), current_size1(0), weight(weight),
              scratch(scratch), scratch_sum(0), scratch1_index(0),
              scratch1(0),is_last_event(false),evt_hdl_next(nullptr)
        {
        }
        RMSNorm2D(RMSNorm2D&)=delete;
        ~RMSNorm2D()
        {
        }

        void initialize() override
        {
            DEBUG_FN_RMS;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_RMS;
            int size1_index = input_index / size2;
            if (size1_index == current_size1)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % size2;
                scratch[input_index] = input;
                scratch_sum += input * input;
            }
            else
            {
                scratch1_index = input_index;
                scratch1 = input;
                is_ready_dispatch = true;
                schedule();
            }
            this->is_last_event = is_last_event;
            if(is_last_event)
                schedule();
        }

        virtual void dispatch() override
        {
            forward_event(evt_hdl_next);
        }

        void forward_event(std::function<void(float, size_t,bool)> evt_hdl) override
        {
            DEBUG_FN_RMS;
            if (is_last_event || is_ready_dispatch)
            {
                float norm = 1.0f / sqrtf(scratch_sum / size2 + EPSILON_RMS);
                for (int k = 0; k < size2; k++)
                {
                    scratch[k] = scratch[k] * weight[k] * norm;
                    if(abs(scratch[k])>DELTA)
                      evt_hdl(scratch[k], current_size1 * size2 + k,false);
                    scratch[k] = 0;
                }
                {
                    scratch[size2-1] = scratch[size2-1] * weight[size2-1] * norm;
                    evt_hdl(scratch[size2-1], (current_size1+1) * size2 -1,true);
                    scratch[size2-1] = 0;
                }

                if (scratch1_index != 0)
                {
                    current_size1 = scratch1_index / size2;
                    scratch[scratch1_index % size2] = scratch1;
                    scratch_sum = scratch1 * scratch1;
                    scratch1 = 0;
                    scratch1_index = 0;
                }
                else
                {
                    scratch_sum = 0;
                    current_size1++;
                }
                is_ready_dispatch = false;
            }
        }

        virtual bool isComplete() override
        {
            return true;
        }

        virtual void setConnectionHandler(FuncHandler&& evt_hdl) override 
        {
            evt_hdl_next = evt_hdl;
        }


    private:
        const int size1;
        const int size2;

        int current_size1;

        const float *const weight;
        float *scratch;
        float scratch_sum;

        int scratch1_index;
        float scratch1;
        bool is_ready_dispatch;
        bool is_last_event;
        FuncHandler evt_hdl_next;
    };
}
