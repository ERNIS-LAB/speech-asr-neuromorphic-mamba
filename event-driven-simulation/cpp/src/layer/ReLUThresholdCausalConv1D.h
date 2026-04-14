#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class ReLUThresholdCausalConv1D : public BaseLayer
    {
    public:
        ReLUThresholdCausalConv1D(int channel_sz, int kernel_sz,int padding, int time_index, float *weight, float* bias, float *scratch,float threshold)
            : channel_sz(channel_sz), kernel_sz(kernel_sz),padding(padding), time_index(time_index), curr_time_index(0), weight(weight), bias(bias),
              scratch(scratch),is_last_event(false),evt_hdl_next(nullptr),threshold(threshold)
        {
            for (int c = 0; c < channel_sz; c++)
            {
                for (int i = 0; i < time_index; i++)
                {
                    scratch[c*time_index+i] = bias[c];
                }
            }
        }
        ReLUThresholdCausalConv1D(ReLUThresholdCausalConv1D&)=delete;
        ~ReLUThresholdCausalConv1D()
        {
        }

        void initialize() override
        {
            DEBUG_FN_CONV1DLAYER;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_CONV1DLAYER;
            int local_time_index = input_index / channel_sz; //timeindex
            if (local_time_index == curr_time_index)
            {
                // TODO assert is_ready_dispatch == false
                int channel_index = input_index % channel_sz;
                if (input > threshold) {
                    for (int k = 0; k < kernel_sz && (k + local_time_index) < time_index; k++)
                    {
                        scratch[channel_index*time_index + k+local_time_index] += input * weight[channel_index*kernel_sz+k];
                    }
                }
            }
            else
            {
                assert(0);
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
            DEBUG_FN_CONV1DLAYER;
            if (is_last_event)
            {
                for (int k = 0; k < channel_sz-1; k++)
                {
                    if (abs(silu(scratch[k * time_index + curr_time_index])) > DELTA)
                        evt_hdl(silu(scratch[k * time_index + curr_time_index]), curr_time_index * channel_sz + k, false);
                    scratch[k * time_index + curr_time_index] = bias[k];
                }
                {
                    evt_hdl(silu(scratch[(channel_sz - 1) * time_index + curr_time_index]), (curr_time_index + 1) * channel_sz - 1, true);
                    scratch[(channel_sz - 1) * time_index + curr_time_index] = bias[channel_sz - 1];
                }

                curr_time_index++;
                is_last_event = false;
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

        float sigmoid(float x)
        {
            return 1.0f / (1.0f + expf(-x));
        }

        float silu(float x)
        {
            return x * sigmoid(x);
        }

    private:
        const int channel_sz;
        const int kernel_sz;
        const int padding;
        const int time_index;

        int curr_time_index;
        const float threshold;

        const float *const weight;
        const float *const bias;
        float *scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;
    };
}