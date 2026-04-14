#pragma once
#include <functional>
#include <math.h>
#include <cassert>

#include "BaseLayer.h"

namespace EventNW
{
    class SNNLIFNode : public BaseLayer
    {
    public:
        SNNLIFNode(int proj_sz, int timestep_sz, float *scratch)
            : proj_sz(proj_sz), timestep_sz(timestep_sz),
              curr_time_index(0), scratch(scratch),
              is_last_event(false), evt_hdl_next(nullptr),state(nullptr)
        {
            state = scratch+proj_sz;
        }
        SNNLIFNode(SNNLIFNode &) = delete;
        ~SNNLIFNode()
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
                // TODO assert is_ready_dispatch == false
                input_index = input_index % proj_sz;
                scratch[input_index] = input;
            }
            else
            {
                // assert
            }
            this->is_last_event = is_last_event;
            if (is_last_event)
            {
                schedule();
            }
        }

        virtual void dispatch() override
        {
            forward_event(evt_hdl_next);
        }

        void multi_step_lif_inplace(float *input) // T,D
        {
            const float decay = 1.0f - 1.0f / TAU;

            for (int d = 0; d < proj_sz; d++)
            {
                // Leaky integration
                state[d] = state[d] * decay + input[d];

                // Spike generation
                input[d] = (state[d] >= THRESHOLDLIF) ? 1.0f : 0.0f;

                // Reset after spike (hard reset)
                if (input[d] > 0.0f)
                {
                    state[d] = 0.0f;
                }
            }
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                multi_step_lif_inplace(scratch);
                for (int i = 0; i < (proj_sz-1); i++)
                {
                        if(evt_hdl && scratch[i]>DELTA)
                            evt_hdl(scratch[i], curr_time_index*proj_sz +i, false);
                        scratch[i] = 0;
                }
                {
                        if(evt_hdl)
                            evt_hdl(scratch[proj_sz-1], curr_time_index*proj_sz +proj_sz-1, true);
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
            evt_hdl_next = evt_hdl;
        }

    private:
        const int proj_sz;
        const int timestep_sz;

        int curr_time_index;

        float *scratch;
        float* state;

        bool is_last_event;
        FuncHandler evt_hdl_next;
    };
}