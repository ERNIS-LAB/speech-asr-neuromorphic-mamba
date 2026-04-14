#pragma once
#include <functional>
#include <iostream>
#include "BaseLayer.h"

namespace EventNW
{
    class InputLayer2D : public BaseLayer
    {
    public:
        InputLayer2D(int size1, int size2, float *input) : 
        current_intput_count(0),input_sz(size1 * size2), hidden_sz(size2),
        input(input),evt_hdl_next(nullptr) {}

        void initialize() override
        {
            DEBUG_FN_INPUTLYR2D;
        }

        void update_event1(float input, size_t input_index,bool is_last_event) override
        {
            DEBUG_FN_INPUTLYR2D;
        }

        void forward_event(std::function<void(float, size_t,bool)> evt_hdl) override
        {
            DEBUG_FN_INPUTLYR2D;
            if(current_intput_count%hidden_sz == 0)
            {
                evt_hdl(input[current_intput_count], current_intput_count, (current_intput_count + 1) == input_sz);
                evt_hdl_next_adder(input[current_intput_count], current_intput_count, (current_intput_count + 1) == input_sz);
            }
            else if(abs(input[current_intput_count])>DELTA)
            {
                evt_hdl(input[current_intput_count], current_intput_count, (current_intput_count + 1) == input_sz);
                evt_hdl_next_adder(input[current_intput_count], current_intput_count, (current_intput_count + 1) == input_sz);
            }

            if (current_intput_count < input_sz)
                current_intput_count++;
        }

        virtual bool isComplete()
        {
            return current_intput_count >= input_sz;
        }

        virtual void setConnectionHandler(FuncHandler&& evt_hdl) override 
        {
            evt_hdl_next = evt_hdl;
        }

        
        virtual void setConnectionHandler(FuncHandler &&evt_hdl1,FuncHandler &&evt_hdl2) override
        {
            evt_hdl_next = evt_hdl1;
            evt_hdl_next_adder = evt_hdl2;
        }

    private:
        int current_intput_count;
        const int input_sz;
        const int hidden_sz;
        float *input;
        FuncHandler evt_hdl_next;
        FuncHandler evt_hdl_next_adder;
    };
}
