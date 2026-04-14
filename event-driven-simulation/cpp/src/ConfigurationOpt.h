#pragma once

#define STATE_SZ 256
#define HIDDEN_SZ 512
#define INTERMEDIATE_SZ 1024
//#define INTERMEDIATE_SZ 1024  //(HIDDEN_SZ * 2)
#define PROJECTED_SZ 2048
#define X_PROJ_SZ 544 //STATE_SZ*2 + TIMESTEP_RANK
//#define PROJECTED_SZ 2048 //2*INTERMEDIATE_SZ
#define TIMESTEP 10
#define TIMESTEP_RANK 32
#define KERNEL_SZ 4
#define PADDING 3
//#define TIMESTEP_RANK 32 //HIDDEN_SZ /16

#define NUM_HEAD 4
#define MAX_TOKENS 10
#define HEAD_DIM (HIDDEN_SZ/NUM_HEAD)
//torch.tensor(1.21619),torch.tensor(0.04091),torch.tensor(0.068),torch.tensor(0.41448),torch.tensor(0.89591),torch.tensor(0.86703),  torch.tensor(0.30048),torch.tensor(0.07527),torch.tensor(0.16097),torch.tensor(0.26204),torch.tensor(0.10686), torch.tensor(0.30782),torch.tensor(0.05318), torch.tensor(0.14144)

#define THRESHOLD1 1.21619
#define THRESHOLD2 0.04091
#define THRESHOLD3 0.068 //attn
#define THRESHOLDQ 0.41448
#define THRESHOLDK 0.89591
#define THRESHOLDV 0.86703
#define THRESHOLD4A 0.30048
#define THRESHOLD5A 0.16097

#define THRESHOLD4B 0.07527
#define THRESHOLD5B 0.26204
#define THRESHOLDCONV1 0.10686
#define THRESHOLDGATE1 0.30782
#define THRESHOLDCONV2 0.05318
#define THRESHOLDGATE2 0.14144


/*
input sparsity 59.9609375
mambap1sparsity 69.990234375 with Threshold 0.30035
mambap2 sparsity 70.05859375 with Threshold 0.13441
sparsity at L1 89.74609375 with Threshold 1.25451
q sparsity 70.1171875 with Threshold 0.36484
k sparsity 89.94140625 with Threshold 0.91576
v sparsity 89.9609375 with Threshold 0.91107
sparsity at attn 71.0546875 with Threshold 0.07079
mambap1sparsity 60.107421875 with Threshold 0.14605
mambap2 sparsity 89.775390625 with Threshold 0.28455
sparsity at L2 61.81640625 with Threshold 0.04334
torch.Size([10, 512])
*/
#define NUM_ATTN_LIF 3
#define QKV_NUM 3

#define TAU 2.0f
#define THRESHOLDLIF 1.0f

#define DELTA 0.0001

#define DEBUG 0

#if DEBUG
  #define DEBUG_FN_RMS std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_INPROJ std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_CONV1DLAYER std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_FCLAYER std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_INPUTLYR2D std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_INPUTLYRDMY std::cout << __PRETTY_FUNCTION__ << std::endl
  #define DEBUG_FN_OUTPUTLYR std::cout << __PRETTY_FUNCTION__ << std::endl
  
#else
  #define DEBUG_FN_RMS (void)0
  #define DEBUG_FN_INPROJ (void)0
  #define DEBUG_FN_CONV1DLAYER (void)0
  #define DEBUG_FN_FCLAYER (void)0
  #define DEBUG_FN_INPUTLYR2D (void)0
  #define DEBUG_FN_INPUTLYRDMY (void)0
  #define DEBUG_FN_OUTPUTLYR (void)0
#endif
