#include <iostream>
#include <vector>
#include "BaseLayer.h"
#include "Pipeline.h"
#include <queue>


using namespace EventNW;

Pipeline::Pipeline(std::initializer_list<EventNW::BaseLayer *> l) : nw_layers(l) {}

void Pipeline::initialize()
{
    int counter = 0;
    for (EventNW::BaseLayer *&layer : nw_layers)
    {
        layer->initialize();
        layer->setPipelineMgr(this,counter++);
    }
}

void Pipeline::update()
{
    nw_layers[0]->forward_event([&](float input, size_t input_index, bool islast)
                                { nw_layers[1]->update_event1(input, input_index, islast); });
    // for (size_t i = 0; i < (nw_layers.size()); i++)
    // {
    //     nw_layers[i]->forward_event([&](float input, size_t input_index) {nw_layers[i+1]->update_event(input, input_index); }, nw_layers[0]->isComplete());
    // }
}

bool Pipeline::isComplete()
{
    return nw_layers[0]->isComplete();
}

void Pipeline::connect1(int src, int dst1)
{
    nw_layers[src]->setConnectionHandler([&,dst1](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst1]->update_event1(input, input_index, islastevent); });
}

void Pipeline::connect1s(int src, int dst1)
{
    nw_layers[src]->setConnectionHandler([&,dst1](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst1]->update_event2(input, input_index, islastevent); });
}

void Pipeline::connect2s(int src, int dst1, int dst2)
{
    nw_layers[src]->setConnectionHandler([&,dst1](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst1]->update_event1(input, input_index, islastevent); },
                                        [&,dst2](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst2]->update_event2(input, input_index, islastevent); });
}

void Pipeline::connect2(int src, int dst1, int dst2)
{
    nw_layers[src]->setConnectionHandler([&,dst1](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst1]->update_event1(input, input_index, islastevent); },
                                        [&,dst2](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst2]->update_event1(input, input_index, islastevent); });
}

void Pipeline::connect3s(int src, int dst1, int dst2, int dst3)
{
    nw_layers[src]->setConnectionHandler([&,dst1](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst1]->update_event1(input, input_index, islastevent); },
                                        [&,dst2](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst2]->update_event2(input, input_index, islastevent); },
                                        [&,dst3](float input, size_t input_index, bool islastevent)
                                        { nw_layers[dst3]->update_event2(input, input_index, islastevent); });
}

void Pipeline::schedule(int i)
{
    //std::cout<<i<<", "<<std::flush;
    q.push(i);
}

void Pipeline::dispatchevents()
{
    while (!q.empty())
    {
        int id = q.front();
        nw_layers[id]->dispatch();
        q.pop();
    }
}

void Pipeline::run()
{
    initialize();
    while (!isComplete())
    {
        dispatchevents();
        update();
    }
    dispatchevents();
}
