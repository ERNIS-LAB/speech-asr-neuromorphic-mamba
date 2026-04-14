#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class Adder2DReluThreshold : public BaseLayer
    {
    public:
        Adder2DReluThreshold(int proj_sz, int timestep_sz, float *scratch, float threshold)
            : proj_sz(proj_sz), timestep_sz(timestep_sz),
              curr_time_indexB(0), curr_time_index(0), scratch(scratch),threshold(threshold),
              is_last_event(false), evt_hdl_next(nullptr),scratch_1(0.0),scratch1_index(0)
        {
        }
        Adder2DReluThreshold(Adder2DReluThreshold &) = delete;
        ~Adder2DReluThreshold()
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
            int local_time_index = input_index / proj_sz; // time index
            if (local_time_index == curr_time_index)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % proj_sz;
                scratch[input_index] = input + scratch[input_index];
                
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
            int local_time_index = input_index / proj_sz; // time index
            if (local_time_index == curr_time_indexB)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % proj_sz;
                scratch[input_index] = input;
            }
            else
            {
                scratch1_index = input_index;
                scratch_1 = input;
                this->is_event_B_ready = true;
                // assert
            }
            this->is_event_B_ready = this->is_event_B_ready|is_last_event;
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
                for (int i = 0; i < (proj_sz-1); i++)
                {
                        if(evt_hdl && scratch[i] > threshold)
                            evt_hdl(scratch[i], curr_time_index*proj_sz +i, false);
                        scratch[i] = 0;
                }
                {
                    scratch[proj_sz - 1] = scratch[proj_sz - 1] > threshold ? scratch[proj_sz - 1] : 0.0;
                    if (evt_hdl)
                        evt_hdl(scratch[proj_sz - 1], curr_time_index * proj_sz + proj_sz - 1, true);
                    scratch[proj_sz - 1] = 0;
                }
                int input_index = scratch1_index % proj_sz;
                scratch[input_index] = scratch_1;
                scratch_1 = 0;
                scratch1_index = 0;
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
        const int timestep_sz;

        int curr_time_index;
        int curr_time_indexB;

        float *scratch;
        float scratch_1;
        const float threshold;
        int scratch1_index;

        bool is_last_event;
        bool is_event_B_ready;
        FuncHandler evt_hdl_next;
    };
}