#pragma once
#include <functional>
#include <iostream>
#include <iomanip>
#include "BaseLayer.h"

namespace EventNW
{
    class OutputLayer : public BaseLayer
    {
    public:
        OutputLayer() {}

        void initialize() override
        {
            DEBUG_FN_OUTPUTLYR;
        }

        void update_event1(float input, size_t input_index,bool is_last_event) override
        {
            DEBUG_FN_OUTPUTLYR;
            std::cout << std::fixed << std::setprecision(4)<< input << ", ";
            newlineneeded= true;
            if(is_last_event)
                forward_event(nullptr);
        }

        void forward_event(std::function<void(float, size_t,bool)> evt_hdl) override
        {
            DEBUG_FN_OUTPUTLYR;
            if (newlineneeded)
            {
              std::cout << std::endl;
              newlineneeded = false;
            }
        }

        virtual bool isComplete()
        {
            return true;
        }
        bool newlineneeded = false;
        int id = 0;
    };
}