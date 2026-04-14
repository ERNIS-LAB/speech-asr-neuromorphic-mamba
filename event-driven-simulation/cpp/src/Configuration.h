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

#define THRESHOLD1 0.0
#define THRESHOLD2 0.0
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
