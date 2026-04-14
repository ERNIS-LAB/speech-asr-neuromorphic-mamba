#pragma once
#include <functional>
#include <math.h>

#include "BaseLayer.h"

namespace EventNW
{
    class BroadcastMatmulExp2D : public BaseLayer
    {
    public:
        BroadcastMatmulExp2D(int proj_sz, int intermediate_sz, int timestep_sz, float *weight, float *scratch)
            : proj_sz(proj_sz), intermediate_sz(intermediate_sz), timestep_sz(timestep_sz), curr_time_index(0), weight(weight),
              scratch(scratch), is_last_event(false), evt_hdl_next(nullptr)
        {
        }
        BroadcastMatmulExp2D(BroadcastMatmulExp2D &) = delete;
        ~BroadcastMatmulExp2D()
        {
        }

        void initialize() override
        {
            DEBUG_FN_INPROJ;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            int local_time_index = input_index / intermediate_sz; // time index
            if (local_time_index == curr_time_index)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % intermediate_sz;
                for (int k = 0; k < proj_sz; k++)
                {
                    scratch[input_index * proj_sz + k] = input * weight[input_index * proj_sz +k];
                }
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
            forward_event(evt_hdl_next);
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                for (int k = 0; k < (intermediate_sz*proj_sz-1); k++)
                {
                    if(evt_hdl && abs(expf(scratch[k])) > DELTA)
                      evt_hdl(expf(scratch[k]), curr_time_index * (intermediate_sz*proj_sz) + k, false);
                    scratch[k] = 0;
                }
                {
                    if(evt_hdl)
                      evt_hdl(expf(scratch[intermediate_sz*proj_sz-1]), (curr_time_index+1) * (intermediate_sz*proj_sz) -1, true);
                    scratch[intermediate_sz*proj_sz-1] = 0;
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

    private:
        const int proj_sz;
        const int intermediate_sz;
        const int timestep_sz;

        int curr_time_index;

        const float *const weight;
        float *scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;
    };
}
