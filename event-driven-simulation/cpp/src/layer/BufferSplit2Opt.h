#pragma once
#include <functional>
#include <math.h>

#include "BaseLayer.h"

namespace EventNW
{
    class BufferSplit2 : public BaseLayer
    {
    public:
        BufferSplit2(int proj_sz, int intermediate_sz, int timestep_sz, float *scratch)
            : proj_sz(proj_sz), intermediate_sz(intermediate_sz), timestep_sz(timestep_sz), curr_time_index(0),
              scratch(scratch), is_last_event(false), evt_hdl_next(nullptr)
        {
        }
        BufferSplit2(BufferSplit2 &) = delete;
        ~BufferSplit2()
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
            forward_event(evt_hdl_next,evt_hdl_nextB);
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl1,std::function<void(float, size_t, bool)> evt_hdl2) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                int tempsz = proj_sz / 2;
                for (int k = 0; k < tempsz - 1; k++)
                {
                    if ((scratch[k]) > 0.0F)
                        evt_hdl1(scratch[k], curr_time_index * tempsz + k, false);
                    scratch[k] = 0;
                }
                {
                    scratch[tempsz - 1] = scratch[tempsz - 1] > 0.0F ? scratch[tempsz - 1]:0.0F;
                    evt_hdl1(scratch[tempsz - 1], (curr_time_index + 1) * tempsz - 1, true);
                    scratch[tempsz - 1] = 0;
                }

                for (int k = tempsz; k < proj_sz - 1; k++)
                {
                    if (scratch[k] > 0.0F)
                        evt_hdl2(scratch[k], curr_time_index * tempsz + (k - tempsz), false);
                    scratch[k] = 0;
                }
                {
                    scratch[proj_sz - 1] = scratch[proj_sz - 1] > 0.0F ? scratch[proj_sz - 1]:0.0F;
                    evt_hdl2(scratch[proj_sz - 1], (curr_time_index + 1) * tempsz - 1, true);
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
            evt_hdl_next = evt_hdl;
        }

        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2) override
        {
            evt_hdl_next = evt_hdl1;
            evt_hdl_nextB = evt_hdl2;
        }

    private:
        const int proj_sz;
        const int intermediate_sz;
        const int timestep_sz;

        int curr_time_index;

        float *scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;
        FuncHandler evt_hdl_nextB;
    };
}