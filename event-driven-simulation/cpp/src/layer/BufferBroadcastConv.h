#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class BufferBroadcastConv : public BaseLayer
    {
    public:
        BufferBroadcastConv(int proj_sz, int timestep_sz, float *scratch, float threshold)
            : proj_sz(proj_sz), timestep_sz(timestep_sz), curr_time_index(0),
              scratch(scratch), is_last_event(false), evt_hdl_nextBmul(nullptr),
              evt_hdl_nextOuterProd(nullptr),evt_hdl_elem(nullptr),threshold(threshold)
        {
        }
        BufferBroadcastConv(BufferBroadcastConv &) = delete;
        ~BufferBroadcastConv()
        {
        }

        void initialize() override
        {
            DEBUG_FN_INPROJ;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            int local_time_index = input_index / proj_sz; // time index
            if (local_time_index == curr_time_index)
            {
                input_index = input_index % proj_sz;
                scratch[input_index] = input;
            }
            else
            {
                // assert
            }
            this->is_last_event = is_last_event;
            if (is_last_event)
                schedule();
        }

        virtual void dispatch() override
        {
            forward_event(evt_hdl_nextBmul,evt_hdl_nextOuterProd,evt_hdl_elem);
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl1,std::function<void(float, size_t, bool)> evt_hdl2,std::function<void(float, size_t, bool)> evt_hdl3) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                for (int k = 0; k < proj_sz - 1; k++)
                {
                    if (scratch[k] > threshold) // (abs(scratch[k]) > DELTA)
                    {
                        evt_hdl1(scratch[k], curr_time_index * proj_sz + k, false);
                        //if (scratch[k] > threshold)
                        {
                            if (evt_hdl2)
                                evt_hdl2(scratch[k], curr_time_index * proj_sz + k, false);
                            if (evt_hdl3)
                                evt_hdl3(scratch[k], curr_time_index * proj_sz + k, false);
                        }
                    }
                    scratch[k] = 0;
                }
                {
                    evt_hdl1(scratch[proj_sz - 1], (curr_time_index + 1) * proj_sz - 1, true);
                    if (evt_hdl2)
                        evt_hdl2(scratch[proj_sz - 1], (curr_time_index + 1) * proj_sz - 1, true);
                    if (evt_hdl3)
                        evt_hdl3(scratch[proj_sz - 1], (curr_time_index + 1) * proj_sz - 1, true);
                    scratch[proj_sz - 1] = 0;
                }

                curr_time_index++;
                is_last_event = false;
            }
        }

        virtual bool isComplete() override
        {
            return true;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl) override
        {
            evt_hdl_nextBmul = evt_hdl;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2) override
        {
            evt_hdl_nextBmul = evt_hdl1;
            evt_hdl_nextOuterProd = evt_hdl2;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2,FuncHandler &&evt_hdl3) override
        {
            evt_hdl_nextBmul = evt_hdl1;
            evt_hdl_nextOuterProd = evt_hdl2;
            evt_hdl_elem = evt_hdl3;
        }

    private:
        const int proj_sz;
        const int timestep_sz;

        int curr_time_index;
        float *scratch;

        bool is_last_event;
        const float threshold;

        FuncHandler evt_hdl_nextBmul;
        FuncHandler evt_hdl_nextOuterProd;
        FuncHandler evt_hdl_elem;
    };
}