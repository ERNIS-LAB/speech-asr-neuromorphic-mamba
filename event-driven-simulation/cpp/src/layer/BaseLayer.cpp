#include "Pipeline.h"

using namespace EventNW;

void BaseLayer::initialize() {}
void BaseLayer::update_event1(float input, size_t input_index, bool is_last_event) {}
void BaseLayer::update_event2(float input, size_t input_index, bool is_last_event) {}
void BaseLayer::forward_event(FuncHandler evt_hdl) {}
void BaseLayer::forward_event(FuncHandler evt_hdl1,FuncHandler evt_hdl2) {}
void BaseLayer::forward_event(FuncHandler evt_hdl1,FuncHandler evt_hdl2, FuncHandler evt_hdl3) {}
bool BaseLayer::isComplete() { return false; };
void BaseLayer::setConnectionHandler(FuncHandler &&evt_hdl) {}
void BaseLayer::setConnectionHandler(FuncHandler &&evt_hdl1, FuncHandler &&evt_hdl2) {}
void BaseLayer::setConnectionHandler(FuncHandler &&evt_hdl1, FuncHandler &&evt_hdl2, FuncHandler &&evt_hdl3) {}
void BaseLayer::dispatch() {}
void BaseLayer::setPipelineMgr(Pipeline *pipeline, int id)
{
    pipelinemgr = pipeline;
    this->id = id;
}

void BaseLayer::schedule()
{
    pipelinemgr->schedule(id);
}
