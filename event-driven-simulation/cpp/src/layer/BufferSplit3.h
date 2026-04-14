#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class BufferSplit3 : public BaseLayer
    {
    public:
        BufferSplit3(int proj_sz, int timestep_sz, int split1_sz, int split2_sz, int split3_sz, float *scratch)
            : proj_sz(proj_sz), timestep_sz(timestep_sz), curr_time_index(0),
              split1_sz(split1_sz),split2_sz(split2_sz), split3_sz(split3_sz),
              scratch(scratch), is_last_event(false), evt_hdl_next(nullptr),evt_hdl_nextB(nullptr),evt_hdl_nextC(nullptr)
        {
        }
        BufferSplit3(BufferSplit3 &) = delete;
        ~BufferSplit3()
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
            forward_event(evt_hdl_next,evt_hdl_nextB,evt_hdl_nextC);
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl1,std::function<void(float, size_t, bool)> evt_hdl2, std::function<void(float, size_t, bool)> evt_hdl3) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                for (int k = 0; k < split1_sz-1; k++)
                {
                    if(abs(scratch[k])>DELTA)
                        evt_hdl1(scratch[k], curr_time_index * split1_sz + k,false);
                    scratch[k] = 0;
                }
                {
                    evt_hdl1(scratch[split1_sz-1], (curr_time_index+1) * split1_sz - 1,true);
                    scratch[split1_sz-1] = 0;
                }

                for (int k = split1_sz; k < split1_sz+split2_sz-1; k++)
                {
                    if(abs(scratch[k])>DELTA)
                        evt_hdl2(scratch[k], curr_time_index * split2_sz + (k-split1_sz),false);
                    scratch[k] = 0;
                }
                {
                    evt_hdl2(scratch[split1_sz+split2_sz-1], (curr_time_index+1) * split2_sz - 1,true);
                    scratch[split1_sz+split2_sz-1] = 0;
                }

                for (int k = split1_sz+split2_sz; k < proj_sz-1; k++)
                {
                    if(abs(scratch[k])>DELTA)
                        evt_hdl3(scratch[k], curr_time_index * split3_sz + (k-split1_sz-split2_sz),false);
                    scratch[k] = 0;
                }
                {
                    evt_hdl3(scratch[proj_sz-1], (curr_time_index+1) * split3_sz - 1,true);
                    scratch[proj_sz-1] = 0;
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
            assert(0);
            evt_hdl_next = evt_hdl;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2) override
        {
            evt_hdl_next = evt_hdl1;
            evt_hdl_nextB = evt_hdl2;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2, FuncHandler &&evt_hdl3) override
        {
            evt_hdl_next = evt_hdl1;
            evt_hdl_nextB = evt_hdl2;
            evt_hdl_nextC = evt_hdl3;
        }

    private:
        const int proj_sz;
        const int timestep_sz;
        const int split1_sz;
        const int split2_sz;
        const int split3_sz;

        int curr_time_index;

        float *scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;
        FuncHandler evt_hdl_nextB;
        FuncHandler evt_hdl_nextC;
    };
}
