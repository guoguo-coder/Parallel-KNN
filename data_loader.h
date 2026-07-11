#pragma once
#include "common.h"

// 全局数据——在data_loader.cpp中定义
extern Sample* train_data;
extern Sample* test_data_orig;
extern Sample* test_data;
extern int     N_train;
extern int     N_test;

// Z-score归一化参数
extern float feat_mean[N_FEATURES];
extern float feat_std[N_FEATURES];

int load_train_data(const char* filename, int max_samples);
int load_test_data(const char* filename, int max_samples);
void compute_norm_params(void);
void normalize_train_data(void);
void normalize_test_data(void);
void free_all_data(void);
