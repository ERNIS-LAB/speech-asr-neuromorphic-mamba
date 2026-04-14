#pragma once
#include <functional>
#include <math.h>

#include "BaseLayer.h"

namespace EventNW
{
    class MambaInProj : public BaseLayer
    {
    public:
        MambaInProj(int proj_sz, int size2, int timestep_sz, float *weight, float *scratch)
            : proj_sz(proj_sz), size2(size2), timestep_sz(timestep_sz), current_size2(0), weight(weight),
              scratch(scratch),is_last_event(false),evt_hdl_next(nullptr)
        {
        }
        MambaInProj(MambaInProj&)=delete;
        ~MambaInProj()
        {
        }

        void initialize() override
        {
            DEBUG_FN_INPROJ;
        }

        void update_event(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            int size2_index = input_index / size2;//time index
            if (size2_index == current_size2)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % size2;
                for (int i = 0; i < proj_sz; i++)
                {
                    scratch[i] += weight[i * size2 + input_index] * input;
                }
            }
            else
            {
                //assert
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
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                //for (int i = 0; i < proj_sz; i++) TODO handle for Z <<-->>
                int tempsz = proj_sz/2;
                for (int k = 0; k < tempsz-1; k++)
                {
                    if(abs(scratch[k])>0.0001)
                        evt_hdl(scratch[k], current_size2 * tempsz + k,false);
                    scratch[k] = 0;
                }
                {
                    evt_hdl(scratch[tempsz-1], (current_size2+1) * tempsz -1,true);
                    scratch[tempsz-1] = 0;
                }

                current_size2++;
                is_last_event = false;
            }
        }

        virtual bool isComplete() override
        {
            return true;
        }

        virtual void setConnectionHandler1(FuncHandler&& evt_hdl) override 
        {
            evt_hdl_next = evt_hdl;
        }


    private:
        const int proj_sz;
        const int size2;
        const int timestep_sz;

        int current_size2;

        const float *const weight;
        float *scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;
    };
}