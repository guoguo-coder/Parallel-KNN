#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "data_loader.h"

#define MAX_TRAIN 100000
#define MAX_TEST  100000

double run_knn_openmp(int* predictions, int num_threads) {
    omp_set_num_threads(num_threads);

    double start = omp_get_wtime();

#pragma omp parallel for schedule(dynamic, 100)
    for (int i = 0; i < N_test; i++) {
        Neighbor neighbors[K];
        int      n_filled = 0;

        for (int j = 0; j < N_train; j++) {
            float dist = euclidean_distance(&test_data[i], &train_data[j]);
            insert_neighbor(neighbors, &n_filled, dist, train_data[j].label);
        }
        predictions[i] = majority_vote(neighbors);
    }

    return omp_get_wtime() - start;
}

void save_predictions(const char* filename, const int* predictions) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { printf("错误: 无法写入 %s\n", filename); return; }
    fprintf(fp, "ID,Label\n");
    for (int i = 0; i < N_test; i++)
        fprintf(fp, "%d,%d\n", i, predictions[i]);
    fclose(fp);
    printf("[输出] 预测结果已保存到: %s\n", filename);
}

int main(int argc, char* argv[]) {
    const char* train_file = "../../train.csv";
    const char* test_file  = "../../pred.csv";
    int max_test    = MAX_TEST;
    int num_threads = 4;

    if (argc >= 2) {
        num_threads = atoi(argv[1]);
        if (num_threads < 1) num_threads = 1;
    }
    if (argc >= 3) {
        max_test = atoi(argv[2]);
        if (max_test <= 0 || max_test > MAX_TEST) max_test = MAX_TEST;
    }

    printf("========================================\n");
    printf("  KNN 风险识别 —— OpenMP 并行版本\n");
    printf("  K=%d, 特征数=%d, 线程数=%d\n", K, N_FEATURES, num_threads);
    printf("========================================\n\n");

    printf("[初始化] 加载数据...\n");
    if (!load_train_data(train_file, MAX_TRAIN)) return 1;
    if (!load_test_data(test_file, max_test))    return 1;

    compute_norm_params();
    normalize_train_data();
    normalize_test_data();

    printf("\n[准备] 训练=%d, 测试=%d, 线程=%d\n", N_train, N_test, num_threads);

    int* predictions = (int*)malloc(sizeof(int) * N_test);
    if (!predictions) { printf("错误: 内存不足\n"); return 1; }

    printf("\n[执行] OpenMP KNN 中...\n");
    double elapsed = run_knn_openmp(predictions, num_threads);

    printf("\n========================================\n");
    printf("  执行统计 (OpenMP, %d 线程)\n", num_threads);
    printf("========================================\n");
    printf("  训练样本: %d\n", N_train);
    printf("  测试样本: %d\n", N_test);
    printf("  计算时间: %.4f 秒\n", elapsed);
    double throughput = (double)N_test / elapsed;
    printf("  吞吐量:   %.1f 样本/秒\n", throughput);
    printf("  单样本耗时: %.4f 毫秒\n", elapsed * 1000.0 / N_test);
    printf("========================================\n");

    save_predictions("predictions_openmp.csv", predictions);

    int count[2] = {0, 0};
    for (int i = 0; i < N_test; i++) count[predictions[i]]++;
    printf("\n预测分布: 无风险=%d (%.1f%%), 有风险=%d (%.1f%%)\n",
           count[0], 100.0*count[0]/N_test,
           count[1], 100.0*count[1]/N_test);

    free(predictions);
    free_all_data();
    return 0;
}
