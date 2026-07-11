#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "data_loader.h"

Sample* train_data     = NULL;
Sample* test_data_orig = NULL;
Sample* test_data      = NULL;
int     N_train        = 0;
int     N_test         = 0;

float feat_mean[N_FEATURES];
float feat_std[N_FEATURES];

// 解析一行CSV（支持双引号括起的字段和普通逗号分隔字段）
static int parse_csv_line(char* line, float* values, int max_cols) {
    int col = 0;
    char* p = line;
    while (*p && col < max_cols) {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '"') {
            p++;
            char* start = p;
            while (*p && *p != '"') p++;
            if (*p) *p++ = '\0';
            values[col++] = (float)atof(start);
            if (*p == ',') p++;
        } else {
            char* start = p;
            while (*p && *p != ',' && *p != '\n' && *p != '\r') p++;
            char saved = *p;
            if (*p) *p++ = '\0';
            values[col++] = (float)atof(start);
            if (saved == ',') continue;
            break;
        }
    }
    return col;
}

int load_train_data(const char* filename, int max_samples) {
    FILE* fp = fopen(filename, "r");
    if (!fp) { printf("ERROR: Cannot open %s\n", filename); return 0; }

    train_data = (Sample*)malloc(sizeof(Sample) * max_samples);
    if (!train_data) { printf("ERROR: Out of memory\n"); fclose(fp); return 0; }

    char line[MAX_LINE_LENGTH];
    float values[128];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; } // 跳过表头

    int count = 0;
    while (fgets(line, sizeof(line), fp) && count < max_samples) {
        int n = parse_csv_line(line, values, 128);
        if (n < 33) continue;  // 至少需要 ID + 31特征 + Label = 33列
        for (int i = 0; i < N_FEATURES; i++)
            train_data[count].features[i] = values[i + 1]; // 跳过ID列
        train_data[count].label = (int)values[32];
        count++;
    }
    fclose(fp);
    N_train = count;
    printf("[Load] Train: %d samples\n", N_train);
    return count;
}

int load_test_data(const char* filename, int max_samples) {
    FILE* fp = fopen(filename, "r");
    if (!fp) { printf("ERROR: Cannot open %s\n", filename); return 0; }

    test_data_orig = (Sample*)malloc(sizeof(Sample) * max_samples);
    test_data      = (Sample*)malloc(sizeof(Sample) * max_samples);
    if (!test_data_orig || !test_data) {
        printf("ERROR: Out of memory\n"); fclose(fp); return 0;
    }

    char line[MAX_LINE_LENGTH];
    float values[128];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; }

    int count = 0;
    while (fgets(line, sizeof(line), fp) && count < max_samples) {
        int n = parse_csv_line(line, values, 128);
        if (n < 32) continue;  // 需要 ID + 31特征 = 32列（无Label）
        for (int i = 0; i < N_FEATURES; i++)
            test_data_orig[count].features[i] = values[i + 1];
        test_data_orig[count].label = -1;  // 无标签，标记为-1
        count++;
    }
    fclose(fp);
    N_test = count;
    printf("[Load] Test: %d samples\n", N_test);
    return count;
}

// 基于训练集计算每个特征的均值和标准差
void compute_norm_params(void) {
    for (int f = 0; f < N_FEATURES; f++) {
        double sum = 0.0, sum2 = 0.0;
        for (int i = 0; i < N_train; i++) {
            double v = train_data[i].features[f];
            sum += v;
            sum2 += v * v;
        }
        feat_mean[f] = (float)(sum / N_train);
        float var = (float)(sum2 / N_train - feat_mean[f] * feat_mean[f]);
        feat_std[f] = (var > 1e-8f) ? sqrtf(var) : 1.0f;  // 防止除零
    }
    printf("[Norm] Parameters computed\n");
}

void normalize_train_data(void) {
    for (int i = 0; i < N_train; i++)
        for (int f = 0; f < N_FEATURES; f++)
            train_data[i].features[f] =
                (train_data[i].features[f] - feat_mean[f]) / feat_std[f];
    printf("[Norm] Train set normalized\n");
}

void normalize_test_data(void) {
    for (int i = 0; i < N_test; i++)
        for (int f = 0; f < N_FEATURES; f++)
            test_data[i].features[f] =
                (test_data_orig[i].features[f] - feat_mean[f]) / feat_std[f];
    printf("[Norm] Test set normalized\n");
}

void free_all_data(void) {
    free(train_data);
    free(test_data_orig);
    free(test_data);
    train_data     = NULL;
    test_data_orig = NULL;
    test_data      = NULL;
}
