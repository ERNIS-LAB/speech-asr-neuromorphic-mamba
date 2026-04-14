#pragma once
#include <functional>

namespace EventNW
{
    class Pipeline;
    class BaseLayer
    {
    public:
        BaseLayer() = default;
        using FuncHandler = std::function<void(float, size_t, bool)>;
        virtual void initialize();
        virtual void update_event1(float input, size_t input_index, bool is_last_event);
        virtual void update_event2(float input, size_t input_index, bool is_last_event);
        virtual void forward_event(FuncHandler evt_hdl);
        virtual void forward_event(FuncHandler evt_hdl1,FuncHandler evt_hdl2);
        virtual void forward_event(FuncHandler evt_hdl1,FuncHandler evt_hdl2,FuncHandler evt_hdl3);
        virtual bool isComplete();
        virtual void setConnectionHandler(FuncHandler &&evt_hdl);
        virtual void setConnectionHandler(FuncHandler &&evt_hdl1, FuncHandler &&evt_hdl2);
        virtual void setConnectionHandler(FuncHandler &&evt_hdl1, FuncHandler &&evt_hdl2, FuncHandler &&evt_hdl3);
        virtual void dispatch();
        virtual void setPipelineMgr(Pipeline *pipeline, int id);

        void schedule();

    private:
        Pipeline *pipelinemgr;
        int id = 0;
    };
}