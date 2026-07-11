#pragma once
#include <math.h>

#define N_FEATURES 31    // 特征维度（V_Time + V1~V30）
#define K 5              // KNN近邻数
#define MAX_LINE_LENGTH 8192

typedef struct {
    float features[N_FEATURES];
    int   label;
} Sample;

typedef struct {
    float dist;
    int   label;
} Neighbor;

// 计算两个样本间的欧氏距离（31维）
inline float euclidean_distance(const Sample* a, const Sample* b) {
    float sum = 0.0f;
    for (int i = 0; i < N_FEATURES; i++) {
        float diff = a->features[i] - b->features[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

// 将(dist, label)按距离升序插入大小为K的有序邻居列表
inline void insert_neighbor(Neighbor* neighbors, int* n_filled,
                             float dist, int label) {
    int n = *n_filled;
    if (n < K) {
        int pos = n;
        for (int i = 0; i < n; i++) {
            if (dist < neighbors[i].dist) { pos = i; break; }
        }
        for (int i = n; i > pos; i--)
            neighbors[i] = neighbors[i - 1];
        neighbors[pos].dist  = dist;
        neighbors[pos].label = label;
        (*n_filled)++;
    } else if (dist < neighbors[K - 1].dist) {
        int pos = K - 1;
        for (int i = 0; i < K - 1; i++) {
            if (dist < neighbors[i].dist) { pos = i; break; }
        }
        for (int i = K - 1; i > pos; i--)
            neighbors[i] = neighbors[i - 1];
        neighbors[pos].dist  = dist;
        neighbors[pos].label = label;
    }
}

// K个最近邻进行多数投票，返回预测类别（0或1）
inline int majority_vote(const Neighbor* neighbors) {
    int count[2] = {0, 0};
    for (int i = 0; i < K; i++)
        count[neighbors[i].label]++;
    return (count[1] > count[0]) ? 1 : 0;
}
