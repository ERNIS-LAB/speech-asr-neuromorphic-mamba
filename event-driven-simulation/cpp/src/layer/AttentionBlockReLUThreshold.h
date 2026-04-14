#pragma once
#include <functional>
#include <math.h>

#include "BaseLayer.h"
#include <cassert>


namespace EventNW
{
    class AttentionBlockReLUThreshold : public BaseLayer
    {
    public:
        AttentionBlockReLUThreshold(int seq_len, int num_head, int embed_dim, float *in_weight, float *in_bias,
        float* out_weight, float* out_bias,float* cache_key,float* cache_val,float* scratch,float threshold,float threshold_q,float threshold_k,float threshold_v)
            : seq_len(seq_len), num_head(num_head), embed_dim(embed_dim), head_dim(embed_dim/num_head),
              qkv_dim(3*embed_dim), curr_time_index(0), in_weight(in_weight),in_bias(in_bias),
              out_weight(out_weight),out_bias(out_bias), cache_key(cache_key), cache_val(cache_val),scratch(scratch),
              is_last_event(false), evt_hdl_next(nullptr),threshold(threshold),threshold_q(threshold_q),threshold_k(threshold_k),threshold_v(threshold_v)
        {
            memcpy(scratch,in_bias,qkv_dim*sizeof(float));
        }
        AttentionBlockReLUThreshold(AttentionBlockReLUThreshold &) = delete;
        ~AttentionBlockReLUThreshold()
        {
        }

        void initialize() override
        {
            DEBUG_FN_INPROJ;
        }

        void update_event1(float input, size_t input_index, bool is_last_event) override
        {
            DEBUG_FN_INPROJ;
            int local_time_index = input_index / embed_dim; // time index
            if (local_time_index == curr_time_index)
            {
                // TODO assert is_ready_dispatch == false
                input_index = input_index % embed_dim;
                for (int i = 0; i < qkv_dim; i++)
                {
                    scratch[i] += in_weight[i * embed_dim + input_index] * input;
                }
            }
            else
            {
                assert(0);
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

        void softmax(float *scores, int len)
        {
            float max = scores[0];
            for (int i = 1; i < len; i++)
                if (scores[i] > max)
                    max = scores[i];

            float sum = 0.0f;
            for (int i = 0; i < len; i++)
            {
                scores[i] = expf(scores[i] - max);
                sum += scores[i];
            }

            for (int i = 0; i < len; i++)
                scores[i] /= sum;
        }
        void softmax_causal(float *scores, int row)
        {
            float max_val = scores[0];
            for (int i = 1; i < row; i++)
                if (scores[i] > max_val)
                    max_val = scores[i];
            float sum = 0.0f;
            for (int i = 0; i <= row; i++)
            {
                scores[i] = expf(scores[i] - max_val);
                sum += scores[i];
            }

            for (int i = 0; i <= row; i++)
            {
                scores[i] /= sum;
            }

            // Set scores after the current timestep to 0 (causal mask)
            for (int i = row + 1; i < seq_len; i++)
            {
                scores[i] = 0.0f;
            }
        }

        float dot_product(const float *a, const float *b, int len)
        {
            float res = 0.0f;
            for (int i = 0; i < len; i++)
                if(a[i]>threshold_q && b[i]>threshold_k)
                    res += a[i] * b[i];
            return res;
        }

        void forward_event(std::function<void(float, size_t, bool)> evt_hdl) override
        {
            DEBUG_FN_INPROJ;
            if (is_last_event)
            {
                // Cache k and v for future use
                memcpy(&cache_key[curr_time_index*num_head*head_dim], &scratch[embed_dim], num_head*head_dim * sizeof(float));
                memcpy(&cache_val[curr_time_index*num_head*head_dim], &scratch[2 * embed_dim], num_head*head_dim * sizeof(float));

                // Compute attention for each head
                bzero(&scratch[embed_dim], 2 * embed_dim*sizeof(float));

                for (int h = 0; h < num_head; h++)
                {
                    float scores[MAX_TOKENS];
                    for (int t = 0; t <= curr_time_index; t++)
                    {
                        scores[t] = dot_product(&scratch[h * head_dim], &cache_key[t*num_head*head_dim + h * head_dim], head_dim) / sqrtf(head_dim);
                    }

                    //softmax(scores, curr_time_index + 1);
                    softmax_causal(scores, curr_time_index);

                    // Weighted sum of V
                    for (int d = 0; d < head_dim; d++)
                    {
                        float sum = 0.0f;
                        for (int t = 0; t <= curr_time_index; t++)
                        {
                            if(cache_val[t*num_head*head_dim+h*head_dim + d]>threshold_v)
                              sum += scores[t] * cache_val[t*num_head*head_dim+h*head_dim + d];
                        }
                        scratch[embed_dim + h * head_dim + d] = sum;
                    }
                }

                // Final output projection y_t = concat @ W_out^T + b_out
                for (int i = 0; i < embed_dim; i++)
                {
                    scratch[2 * embed_dim + i] = out_bias[i];
                    for (int j = 0; j < embed_dim; j++)
                    {
                        scratch[2 * embed_dim + i] += out_weight[i*embed_dim +j] * scratch[embed_dim + j];
                    }
                }
                for (int k = 0; k < embed_dim-1; k++)
                {
                    if(scratch[2 * embed_dim + k] > threshold)
                        evt_hdl(scratch[2 * embed_dim + k], curr_time_index * embed_dim + k, false);
                }
                {
                    scratch[2 * embed_dim + embed_dim-1] = scratch[2 * embed_dim + embed_dim-1] > threshold ? scratch[2 * embed_dim + embed_dim-1] : 0.0;
                    evt_hdl(scratch[2 * embed_dim + embed_dim-1], curr_time_index * embed_dim + embed_dim-1, true);
                }
                memcpy(scratch, in_bias, qkv_dim * sizeof(float));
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
        const int seq_len;
        const int num_head;
        const int embed_dim;
        const int head_dim;
        const int qkv_dim;

        int curr_time_index;
        float threshold;
        float threshold_q;
        float threshold_k;
        float threshold_v;

        const float *const in_weight;
        const float *const in_bias;
        const float *const out_weight;
        const float *const out_bias;

        float* cache_key;
        float* cache_val;
        float* scratch;

        bool is_last_event;
        FuncHandler evt_hdl_next;



    };
}