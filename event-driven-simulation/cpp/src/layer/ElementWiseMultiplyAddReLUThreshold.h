#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class ElementWiseMultiplyAddReLUThreshold : public BaseLayer
    {
    public:
        ElementWiseMultiplyAddReLUThreshold(int proj_sz, int intermediate_sz, int timestep_sz, float* weight, float *scratchB,float threshold)
            : proj_sz(proj_sz), intermediate_sz(intermediate_sz), timestep_sz(timestep_sz),
              curr_time_indexB(0), curr_time_index(0), weight(weight),threshold(threshold),
              scratchB(scratchB), is_last_event(false), evt_hdl_next(nullptr)
        {
        }
        ElementWiseMultiplyAddReLUThreshold(ElementWiseMultiplyAddReLUThreshold &) = delete;
        ~ElementWiseMultiplyAddReLUThreshold()
        {
        }

        void initialize() override
        {
            DEBUG_FN_INPROJ;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            assert(this->is_event_B_ready);
            int local_time_index = input_index / intermediate_sz; // time index
            if (local_time_index == curr_time_index)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % intermediate_sz;
                scratchB[input_index] += input;
            }
            else
            {
                // assert
            }
            this->is_last_event = is_last_event;
            if (is_last_event)
            {
                schedule();
                this->is_event_B_ready = false;
            }
        }

        void update_event2(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            //assert(is_event_B_ready);
            assert(!is_event_B_ready);
            int local_time_index = input_index / intermediate_sz; // time index
            if (local_time_index == curr_time_indexB)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % intermediate_sz;
                scratchB[input_index] = input*weight[input_index];
            }
            else
            {
                // assert
            }
            this->is_event_B_ready = is_last_event;
        }

        virtual void dispatch() override
        {
            forward_event(evt_hdl_next);
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                for (int i = 0; i < (intermediate_sz - 1); i++)
                {
                    if (evt_hdl && scratchB[i] > threshold)
                        evt_hdl(scratchB[i], curr_time_index * intermediate_sz + i, false);
                    scratchB[i] = 0;
                }
                {
                    scratchB[intermediate_sz - 1] = scratchB[intermediate_sz - 1] > threshold ? scratchB[intermediate_sz - 1] : 0.0;
                    if (evt_hdl)
                        evt_hdl(scratchB[intermediate_sz - 1], (curr_time_index + 1) * intermediate_sz - 1, true);
                    scratchB[intermediate_sz - 1] = 0;
                }

                curr_time_index++;
                curr_time_indexB++;
                is_last_event = false;
            }
        }

        virtual bool isComplete() override
        {
            return true;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl) override
        {
            evt_hdl_next = evt_hdl;
        }

    private:
        const int proj_sz;
        const int intermediate_sz;
        const int timestep_sz;

        int curr_time_index;
        int curr_time_indexB;

        float threshold;

        float* weight;
        float* scratchB;

        bool is_last_event;
        bool is_event_B_ready;
        FuncHandler evt_hdl_next;
    };
}