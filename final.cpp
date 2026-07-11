#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <mpi.h>
#include "data_loader.h"

#define MAX_TRAIN 100000
#define MAX_TEST  100000

// ======================== 串行KNN ========================
double run_knn_serial(int* predictions) {
    double start = omp_get_wtime();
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

// ======================== OpenMP并行KNN ========================
// 并行策略：外层测试样本循环无数据依赖，使用dynamic调度自动负载均衡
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

// ======================== MPI并行KNN ========================
// 通信策略：广播训练集 + 均分测试集 + 汇总预测结果，全程仅两次通信
double run_knn_mpi(int* predictions, int world_size, int my_rank) {
    if (my_rank != 0) {
        train_data = (Sample*)malloc(sizeof(Sample) * N_train);
    }
    // 主进程将训练数据广播给所有进程
    for (int i = 0; i < N_train; i++) {
        MPI_Bcast(train_data[i].features, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&train_data[i].label, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    // 按进程数均分测试样本（处理不能整除的情况）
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

    // 各进程独立并行计算（此阶段无通信）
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

    // 汇总各进程的预测结果（主进程用MPI_IN_PLACE避免缓冲区别名）
    int* rc = NULL;
    int* ds = NULL;
    if (my_rank == 0) {
        rc = (int*)malloc(sizeof(int) * world_size);
        ds = (int*)malloc(sizeof(int) * world_size);
        for (int p = 0; p < world_size; p++) {
            rc[p] = local_N + ((p < remainder) ? 1 : 0);
            ds[p] = (p < remainder) ? p * (local_N + 1) : p * local_N + remainder;
        }
        MPI_Gatherv(MPI_IN_PLACE, my_N, MPI_INT,
                    predictions, rc, ds, MPI_INT, 0, MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(predictions + start_idx, my_N, MPI_INT,
                    NULL, NULL, NULL, MPI_INT, 0, MPI_COMM_WORLD);
    }
    if (my_rank == 0) { free(rc); free(ds); }

    // 取各进程最大耗时作为最终计时
    double max_elapsed;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank != 0) { free(train_data); train_data = NULL; }
    return max_elapsed;
}

// 预测结果写入CSV文件
void save_predictions(const char* filename, const int* predictions) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { printf("ERROR: Cannot write %s\n", filename); return; }
    fprintf(fp, "ID,Label\n");
    for (int i = 0; i < N_test; i++)
        fprintf(fp, "%d,%d\n", i, predictions[i]);
    fclose(fp);
    printf("[Output] Predictions saved to: %s\n", filename);
}

int main(int argc, char* argv[]) {
    int mpi_provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_provided);

    int my_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (argc < 2) {
        if (my_rank == 0) {
            printf("========================================\n");
            printf("  KNN Risk Identification\n");
            printf("  Parallel Programming Final Project\n");
            printf("========================================\n\n");
            printf("Usage:\n");
            printf("  %s serial  [N_test]              - Serial\n", argv[0]);
            printf("  %s openmp  <threads> [N_test]    - OpenMP\n", argv[0]);
            printf("  mpiexec -n <N> %s mpi [N_test]   - MPI\n", argv[0]);
        }
        MPI_Finalize();
        return 0;
    }

    // CSV文件路径
    const char* train_file = "../../../train.csv";
    const char* test_file  = "../../../pred.csv";
    const char* mode       = argv[1];
    int max_test           = MAX_TEST;
    int num_threads        = 4;

    if (strcmp(mode, "serial") == 0) {
        if (argc >= 3) max_test = atoi(argv[2]);
    } else if (strcmp(mode, "openmp") == 0) {
        if (argc >= 3) num_threads = atoi(argv[2]);
        if (argc >= 4) max_test    = atoi(argv[3]);
    } else if (strcmp(mode, "mpi") == 0) {
        if (argc >= 3) max_test = atoi(argv[2]);
    } else {
        if (my_rank == 0) printf("ERROR: Unknown mode '%s'\n", mode);
        MPI_Finalize();
        return 1;
    }
    if (max_test < 1 || max_test > MAX_TEST) max_test = MAX_TEST;
    if (num_threads < 1) num_threads = 1;

    // 仅主进程加载数据和归一化
    if (my_rank == 0) {
        printf("\n========================================\n");
        printf("  KNN Risk Identification - %s\n", mode);
        printf("  K=%d, Features=%d\n", K, N_FEATURES);
        printf("========================================\n\n");

        printf("[Init] Loading data...\n");
        if (!load_train_data(train_file, MAX_TRAIN)) { MPI_Abort(MPI_COMM_WORLD, 1); }
        if (!load_test_data(test_file, max_test))    { MPI_Abort(MPI_COMM_WORLD, 1); }

        compute_norm_params();
        normalize_train_data();
        normalize_test_data();
        printf("[Ready] Train=%d, Test=%d\n\n", N_train, N_test);
    }

    // MPI模式需要广播数据和归一化参数给所有进程
    if (strcmp(mode, "mpi") == 0) {
        MPI_Bcast(&N_train, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&N_test,  1, MPI_INT, 0, MPI_COMM_WORLD);
        if (my_rank != 0) {
            test_data = (Sample*)malloc(sizeof(Sample) * N_test);
        }
        MPI_Bcast(feat_mean, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(feat_std,  N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
        for (int i = 0; i < N_test; i++)
            MPI_Bcast(test_data[i].features, N_FEATURES, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    int* predictions = (int*)malloc(sizeof(int) * N_test);
    double elapsed = 0.0;

    // 根据命令行参数选择运行模式
    if (strcmp(mode, "serial") == 0) {
        if (my_rank == 0) printf("[Run] Serial KNN...\n");
        elapsed = run_knn_serial(predictions);
    } else if (strcmp(mode, "openmp") == 0) {
        if (my_rank == 0) printf("[Run] OpenMP KNN (threads=%d)...\n", num_threads);
        elapsed = run_knn_openmp(predictions, num_threads);
    } else if (strcmp(mode, "mpi") == 0) {
        if (my_rank == 0) printf("[Run] MPI KNN (processes=%d)...\n", world_size);
        elapsed = run_knn_mpi(predictions, world_size, my_rank);
    }

    // 主进程输出统计结果
    if (my_rank == 0) {
        printf("\n========================================\n");
        printf("  Results\n");
        printf("========================================\n");
        printf("  Mode:       %s\n", mode);
        if (strcmp(mode, "openmp") == 0)
            printf("  Threads:    %d\n", num_threads);
        else if (strcmp(mode, "mpi") == 0)
            printf("  Processes:  %d\n", world_size);
        else
            printf("  Threads:    1 (serial)\n");
        printf("  Train:      %d samples\n", N_train);
        printf("  Test:       %d samples\n", N_test);
        printf("  K:          %d\n", K);
        printf("  Time:       %.4f s\n", elapsed);
        printf("  Throughput: %.1f samples/s\n", (double)N_test / elapsed);
        printf("========================================\n");

        char outfile[128];
        sprintf_s(outfile, sizeof(outfile), "predictions_%s.csv", mode);
        save_predictions(outfile, predictions);

        int c0 = 0, c1 = 0;
        for (int i = 0; i < N_test; i++) {
            if (predictions[i] == 0) c0++; else c1++;
        }
        printf("Prediction: NoRisk=%d (%.1f%%), Risk=%d (%.1f%%)\n",
               c0, 100.0 * c0 / N_test, c1, 100.0 * c1 / N_test);
    }

    free(predictions);
    if (my_rank == 0) {
        free_all_data();
    } else if (strcmp(mode, "mpi") == 0) {
        free(test_data);
    }

    MPI_Finalize();
    return 0;
}
