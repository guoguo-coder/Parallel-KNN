#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "data_loader.h"

#define MAX_TRAIN 100000
#define MAX_TEST  100000

double run_knn_mpi(int* predictions, int world_size, int my_rank) {
    // 广播训练集到所有进程
    if (my_rank != 0) {
        train_data = (Sample*)malloc(sizeof(Sample) * N_train);
        if (!train_data) {
            printf("错误: 进程 %d 内存不足\n", my_rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // 逐条广播训练样本
    for (int i = 0; i < N_train; i++) {
        MPI_Bcast(train_data[i].features, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&train_data[i].label, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    // 计算本进程负责的测试样本范围（处理不能整除的情况）
    int local_N   = N_test / world_size;
    int remainder = N_test % world_size;
    int start_idx, end_idx;
    if (my_rank < remainder) {
        start_idx = my_rank * (local_N + 1);
        end_idx   = start_idx + local_N + 1;
    } else {
        start_idx = my_rank * local_N + remainder;
        end_idx   = start_idx + local_N;
    }
    int my_N = end_idx - start_idx;

    // --- 核心计算（计时仅含KNN计算部分）---
    double start = MPI_Wtime();

    for (int i = start_idx; i < end_idx; i++) {
        Neighbor neighbors[K];
        int      n_filled = 0;

        for (int j = 0; j < N_train; j++) {
            float dist = euclidean_distance(&test_data[i], &train_data[j]);
            insert_neighbor(neighbors, &n_filled, dist, train_data[j].label);
        }
        predictions[i] = majority_vote(neighbors);
    }

    double end = MPI_Wtime();
    double local_elapsed = end - start;
    // --- 计时结束 ---

    // 收集各进程的预测结果到进程0
    int* recvcounts = NULL;
    int* displs     = NULL;
    if (my_rank == 0) {
        recvcounts = (int*)malloc(sizeof(int) * world_size);
        displs     = (int*)malloc(sizeof(int) * world_size);
        for (int p = 0; p < world_size; p++) {
            if (p < remainder) {
                recvcounts[p] = local_N + 1;
                displs[p]     = p * (local_N + 1);
            } else {
                recvcounts[p] = local_N;
                displs[p]     = p * local_N + remainder;
            }
        }
    }

    MPI_Gatherv(predictions + start_idx, my_N, MPI_INT,
                predictions, recvcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    if (my_rank == 0) {
        free(recvcounts);
        free(displs);
    }

    // 取所有进程中的最大耗时
    double max_elapsed;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank != 0) {
        free(train_data);
        train_data = NULL;
    }

    return max_elapsed;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int my_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const char* train_file = "../../train.csv";
    const char* test_file  = "../../pred.csv";
    int max_test = MAX_TEST;

    if (argc >= 2) {
        max_test = atoi(argv[1]);
        if (max_test <= 0 || max_test > MAX_TEST) max_test = MAX_TEST;
    }

    if (my_rank == 0) {
        printf("========================================\n");
        printf("  KNN 风险识别 —— MPI 并行版本\n");
        printf("  K=%d, 特征数=%d, 进程数=%d\n", K, N_FEATURES, world_size);
        printf("========================================\n\n");
        printf("[初始化] 进程0加载数据...\n");
    }

    // 只有进程0加载数据
    if (my_rank == 0) {
        if (!load_train_data(train_file, MAX_TRAIN)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (!load_test_data(test_file, max_test)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        compute_norm_params();
        normalize_train_data();
        normalize_test_data();
    }

    // 广播数据规模
    MPI_Bcast(&N_train, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N_test,  1, MPI_INT, 0, MPI_COMM_WORLD);

    // 非进程0需要分配测试数据内存
    if (my_rank != 0) {
        test_data = (Sample*)malloc(sizeof(Sample) * N_test);
        if (!test_data) {
            printf("错误: 进程 %d 内存不足\n", my_rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // 广播归一化参数
    MPI_Bcast(feat_mean, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(feat_std,  N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 广播测试数据
    for (int i = 0; i < N_test; i++) {
        MPI_Bcast(test_data[i].features, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    if (my_rank == 0) {
        printf("[准备] 训练=%d, 测试=%d, 进程=%d\n", N_train, N_test, world_size);
    }

    int* predictions = (int*)malloc(sizeof(int) * N_test);
    if (!predictions) {
        printf("错误: 进程 %d 内存不足\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (my_rank == 0) printf("\n[执行] MPI KNN 中...\n");

    double elapsed = run_knn_mpi(predictions, world_size, my_rank);

    if (my_rank == 0) {
        printf("\n========================================\n");
        printf("  执行统计 (MPI, %d 进程)\n", world_size);
        printf("========================================\n");
        printf("  训练样本: %d\n", N_train);
        printf("  测试样本: %d\n", N_test);
        printf("  计算时间: %.4f 秒 (各进程最大耗时)\n", elapsed);
        double throughput = (double)N_test / elapsed;
        printf("  吞吐量:   %.1f 样本/秒\n", throughput);
        printf("========================================\n");

        // 保存结果
        FILE* fp = fopen("predictions_mpi.csv", "w");
        if (fp) {
            fprintf(fp, "ID,Label\n");
            for (int i = 0; i < N_test; i++)
                fprintf(fp, "%d,%d\n", i, predictions[i]);
            fclose(fp);
            printf("[输出] 预测结果已保存到: predictions_mpi.csv\n");
        }

        int count[2] = {0, 0};
        for (int i = 0; i < N_test; i++) count[predictions[i]]++;
        printf("\n预测分布: 无风险=%d (%.1f%%), 有风险=%d (%.1f%%)\n",
               count[0], 100.0*count[0]/N_test,
               count[1], 100.0*count[1]/N_test);
    }

    free(predictions);
    if (my_rank == 0) free_all_data();
    if (my_rank != 0) free(test_data);

    MPI_Finalize();
    return 0;
}
