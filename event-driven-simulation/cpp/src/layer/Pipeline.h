#pragma once

#include <iostream>
#include <vector>
#include <queue>

#include "BaseLayer.h"

namespace EventNW
{
    class Pipeline
    {
    public:
        Pipeline(std::initializer_list<EventNW::BaseLayer *> l);
        void initialize();
        void update();
        bool isComplete();
        void connect1(int src, int dst1);
        void connect1s(int src, int dst1);
        void connect2(int src, int dst1,int dst2);
        void connect2s(int src, int dst1,int dst2);
        void connect3s(int src, int dst1,int dst2, int dst3);
        void schedule(int src);
        void dispatchevents();
        void run();

    private:
        std::vector<EventNW::BaseLayer *> nw_layers;
        std::queue<int> q;
    };
}
