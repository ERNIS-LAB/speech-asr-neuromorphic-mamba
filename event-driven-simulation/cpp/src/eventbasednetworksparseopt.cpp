// eventbasednetwork.cpp : Defines the entry point for the application.
//

#include <cstring>
#include "ConfigurationOpt.h"
#include "layer/Pipeline.h"
#include "layer/RMSNorm2D.h"
#include "layer/InputLayer2D.h"
#include "layer/ReLUThresholdCausalConv1D.h"
#include "layer/OutputLayer.h"
#include "layer/Matmul2D.h"
#include "layer/BufferSplit2Opt.h"
#include "layer/BufferBroadcast.h"
#include "layer/BufferBroadcastConv.h"

#include "layer/BufferSplit3.h"
#include "layer/LinearSoftPlus.h"
#include "layer/OuterProduct2D.h"
#include "layer/OuterProduct3DOpt.h"
#include "layer/BroadcastMatmulExp2D.h"
#include "layer/RecurrentState.h"
#include "layer/InnerProduct2D.h"
#include "layer/ElementWiseMultiplyAddReLUThreshold.h"
#include "layer/ElementWiseMultiplyOpt.h"
#include "layer/Adder2D.h"
#include "layer/AttentionBlockReLUThreshold.h"
#include "layer/Adder2DReluThreshold.h"
namespace Mamba {
#include "weights.h"
}

using namespace std;
using namespace EventNW;

float scratch_rmsnorm[HIDDEN_SZ] = {0.0};
float scratch_rmsnorm1[HIDDEN_SZ] = {0.0};
float scratch_addnorm1[HIDDEN_SZ] = {0.0};
float scratch_mambainproj[PROJECTED_SZ] = {0.0};
float scratch_buffer1[PROJECTED_SZ] = {0.0};
float scratch_buffer2[INTERMEDIATE_SZ] = {0.0};
float scratch_buffer3[INTERMEDIATE_SZ] = {0.0};
float scratch_conv1dcausal[INTERMEDIATE_SZ*TIMESTEP] = {0.0};
float scratch_mambaxproj[X_PROJ_SZ] = {0.0};
float scratch_linearsftplus[INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct1[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct2[STATE_SZ] = {0.0};
float scratch_outerproduct3[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct4[INTERMEDIATE_SZ] = {0.0};
float scratch_broadcast[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float ssm_state[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_recurrentstate[STATE_SZ*INTERMEDIATE_SZ] = {0.0};

float scratch_innerproduct1[INTERMEDIATE_SZ] = {0.0};
float scratch_innerproduct2[STATE_SZ] = {0.0};
float scratch_elementwiseadd[INTERMEDIATE_SZ] = {0.0};
float scratch_elementwise[2*INTERMEDIATE_SZ] = {0.0};
float scratch_adder[HIDDEN_SZ] = {0.0};
float scratch_adder1[HIDDEN_SZ] = {0.0};
float scratch_outproj[HIDDEN_SZ] = {0.0};

//second mamba
float scratch_rmsnormB[HIDDEN_SZ] = {0.0};
float scratch_mambainprojB[PROJECTED_SZ] = {0.0};
float scratch_buffer1B[PROJECTED_SZ] = {0.0};
float scratch_buffer2B[INTERMEDIATE_SZ] = {0.0};
float scratch_buffer3B[INTERMEDIATE_SZ] = {0.0};
float scratch_conv1dcausalB[INTERMEDIATE_SZ*TIMESTEP] = {0.0};
float scratch_mambaxprojB[X_PROJ_SZ] = {0.0};
float scratch_linearsftplusB[INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct1B[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct2B[STATE_SZ] = {0.0};
float scratch_outerproduct3B[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_outerproduct4B[INTERMEDIATE_SZ] = {0.0};
float scratch_broadcastB[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float ssm_stateB[STATE_SZ*INTERMEDIATE_SZ] = {0.0};
float scratch_recurrentstateB[STATE_SZ*INTERMEDIATE_SZ] = {0.0};

float scratch_innerproduct1B[INTERMEDIATE_SZ] = {0.0};
float scratch_innerproduct2B[STATE_SZ] = {0.0};
float scratch_elementwiseaddB[INTERMEDIATE_SZ] = {0.0};
float scratch_elementwiseB[2*INTERMEDIATE_SZ] = {0.0};
float scratch_adderB[HIDDEN_SZ] = {0.0};
float scratch_outprojB[HIDDEN_SZ] = {0.0};
float scratch_secondinput[HIDDEN_SZ] = {0.0};

//end
float cache_key[MAX_TOKENS*NUM_HEAD*HEAD_DIM] = {0.0};
float cache_val[MAX_TOKENS*NUM_HEAD*HEAD_DIM] = {0.0};
float scratch_attention[QKV_NUM*HIDDEN_SZ] = {0.0};

int main()
{
    Pipeline pipeline1({ new InputLayer2D(TIMESTEP,HIDDEN_SZ,reinterpret_cast<float*>(Mamba::input)),
            /*1*/  new RMSNorm2D(TIMESTEP,HIDDEN_SZ,reinterpret_cast<float*>(Mamba::mamba_layers1_norm_weight),scratch_rmsnorm),
            /*2*/  new Matmul2D(PROJECTED_SZ,HIDDEN_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_in_proj_weight),scratch_mambainproj),
            /*3*/  new BufferSplit2(PROJECTED_SZ,HIDDEN_SZ,TIMESTEP,scratch_buffer1),
            /*4*/  new ReLUThresholdCausalConv1D(INTERMEDIATE_SZ,KERNEL_SZ, PADDING, TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_conv1d_weight),reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_conv1d_bias),scratch_conv1dcausal,THRESHOLD4A),
            /*5*/  new BufferBroadcastConv(INTERMEDIATE_SZ,TIMESTEP,scratch_buffer2,THRESHOLDCONV1),
            /*6*/  new Matmul2D(X_PROJ_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_x_proj_weight),scratch_mambaxproj),
            /*7*/  new BufferSplit3(X_PROJ_SZ,TIMESTEP,TIMESTEP_RANK,STATE_SZ,STATE_SZ,scratch_buffer2),
            /*8*/  new LinearSoftPlus(INTERMEDIATE_SZ,TIMESTEP_RANK,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_dt_proj_weight),reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_dt_proj_bias),scratch_linearsftplus),
            /*9*/  new BufferBroadcast(INTERMEDIATE_SZ,TIMESTEP,scratch_buffer3),
            /*10*/ new BroadcastMatmulExp2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_A_log),scratch_broadcast),
            /*11*/ new OuterProduct2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_outerproduct1,scratch_outerproduct2),
            /*12*/ new OuterProduct3D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_outerproduct3,scratch_outerproduct4),
            /*13*/ new RecurrentState(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,ssm_state,scratch_recurrentstate),
            /*14*/ new InnerProduct2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_innerproduct1,scratch_innerproduct2),
            /*15*/ new ElementWiseMultiplyAddReLUThreshold(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_D),scratch_elementwiseadd,THRESHOLD4B),
            /*16*/ new ElementWiseMultiply(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_elementwise,THRESHOLDGATE1),
            /*17*/ new Matmul2D(HIDDEN_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers1_mixer_out_proj_weight),scratch_outproj),
            /*18*/ new Adder2DReluThreshold(HIDDEN_SZ,TIMESTEP,scratch_adder,THRESHOLD1),
            /*19*/ new BufferBroadcast(HIDDEN_SZ,TIMESTEP,scratch_addnorm1),
            /*20*/ new RMSNorm2D(TIMESTEP,HIDDEN_SZ,reinterpret_cast<float*>(Mamba::mamba_norm_weight),scratch_rmsnorm1),
            /*21*/ new AttentionBlockReLUThreshold(TIMESTEP,NUM_HEAD,HIDDEN_SZ,reinterpret_cast<float*>(Mamba::self_att_att_in_proj_weight),reinterpret_cast<float*>(Mamba::self_att_att_in_proj_bias),reinterpret_cast<float*>(Mamba::self_att_att_out_proj_weight),reinterpret_cast<float*>(Mamba::self_att_att_out_proj_bias),cache_key,cache_val,scratch_attention,THRESHOLD3,THRESHOLDQ,THRESHOLDK,THRESHOLDV),
            /*22*/ new Adder2D(HIDDEN_SZ,TIMESTEP,scratch_adder1),

            /*23*/  new BufferBroadcast(HIDDEN_SZ,TIMESTEP,scratch_secondinput),
            /*24*/  new RMSNorm2D(TIMESTEP,HIDDEN_SZ,reinterpret_cast<float*>(Mamba::mamba_layers2_norm_weight),scratch_rmsnormB),
            /*25*/  new Matmul2D(PROJECTED_SZ,HIDDEN_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_in_proj_weight),scratch_mambainprojB),
            /*26*/  new BufferSplit2(PROJECTED_SZ,HIDDEN_SZ,TIMESTEP,scratch_buffer1B),
            /*27*/  new ReLUThresholdCausalConv1D(INTERMEDIATE_SZ,KERNEL_SZ, PADDING, TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_conv1d_weight),reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_conv1d_bias),scratch_conv1dcausalB,THRESHOLD5A),
            /*28*/  new BufferBroadcastConv(INTERMEDIATE_SZ,TIMESTEP,scratch_buffer2B,THRESHOLDCONV2),
            /*29*/  new Matmul2D(X_PROJ_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_x_proj_weight),scratch_mambaxprojB),
            /*30*/  new BufferSplit3(X_PROJ_SZ,TIMESTEP,TIMESTEP_RANK,STATE_SZ,STATE_SZ,scratch_buffer2B),
            /*31*/  new LinearSoftPlus(INTERMEDIATE_SZ,TIMESTEP_RANK,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_dt_proj_weight),reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_dt_proj_bias),scratch_linearsftplusB),
            /*32*/  new BufferBroadcast(INTERMEDIATE_SZ,TIMESTEP,scratch_buffer3B),
            /*33*/ new BroadcastMatmulExp2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_A_log),scratch_broadcastB),
            /*34*/ new OuterProduct2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_outerproduct1B,scratch_outerproduct2B),
            /*35*/ new OuterProduct3D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_outerproduct3B,scratch_outerproduct4B),
            /*36*/ new RecurrentState(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,ssm_stateB,scratch_recurrentstateB),
            /*37*/ new InnerProduct2D(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_innerproduct1B,scratch_innerproduct2B),
            /*38*/ new ElementWiseMultiplyAddReLUThreshold(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_D),scratch_elementwiseaddB,THRESHOLD5B),
            /*39*/ new ElementWiseMultiply(STATE_SZ,INTERMEDIATE_SZ,TIMESTEP,scratch_elementwiseB,THRESHOLDGATE2),
            /*40*/ new Matmul2D(HIDDEN_SZ,INTERMEDIATE_SZ,TIMESTEP,reinterpret_cast<float*>(Mamba::mamba_layers2_mixer_out_proj_weight),scratch_outprojB),
            /*41*/ new Adder2DReluThreshold(HIDDEN_SZ,TIMESTEP,scratch_adderB,THRESHOLD2),

            /*42*/ new OutputLayer() });

    pipeline1.connect2s(0,1,18);
    pipeline1.connect1(1,2);
    pipeline1.connect1(2,3);
    pipeline1.connect2s(3,4,16);
    pipeline1.connect1(4,5);
    //pipeline1.connect1(5,6);
    pipeline1.connect3s(5,6,12,15);
    pipeline1.connect1(6,7);
    pipeline1.connect3s(7,8,11,14);//todo change 10
    //pipeline1.connect2s(7,8,11);//todo change 10
    pipeline1.connect1(8,9);
    pipeline1.connect2(9,10,11);
    pipeline1.connect1(11,12);
    pipeline1.connect1s(10,13);
    pipeline1.connect1(12,13);
    pipeline1.connect1(13,14);
    pipeline1.connect1(14,15);
    pipeline1.connect1(15,16);
    pipeline1.connect1(16,17);
    pipeline1.connect1(17,18);
    pipeline1.connect1(18,19);
    pipeline1.connect2s(19,20,22);
    pipeline1.connect1(20,21);
    pipeline1.connect1(21,22);
    pipeline1.connect1(22,23);


    //second mamba
    pipeline1.connect2s(23, 24, 41);
    pipeline1.connect1(24, 25);
    pipeline1.connect1(25, 26);
    pipeline1.connect2s(26, 27, 39);
    pipeline1.connect1(27, 28);
    pipeline1.connect3s(28, 29, 35, 38);
    pipeline1.connect1(29, 30);
    pipeline1.connect3s(30, 31, 34, 37);
    pipeline1.connect1(31, 32);
    pipeline1.connect2(32, 33, 34);
    pipeline1.connect1(34, 35);
    pipeline1.connect1s(33, 36);
    pipeline1.connect1(35, 36);
    pipeline1.connect1(36, 37);
    pipeline1.connect1(37, 38);
    pipeline1.connect1(38, 39);
    pipeline1.connect1(39, 40);
    pipeline1.connect1(40, 41);
    pipeline1.connect1(41, 42);

    pipeline1.run();
    return 0;
}
