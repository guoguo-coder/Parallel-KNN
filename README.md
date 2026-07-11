# Parallel K-Nearest Neighbors (KNN) Algorithm

## Overview
Parallel implementation of KNN classification using **OpenMP** (shared-memory) and **MPI** (message-passing) on the Tianchi 2018 Risk Identification dataset (100k training + 100k testing samples, 31 features).

## Key Results
- OpenMP: **12.86x speedup** with 16 threads (efficiency 80.4%)
- MPI: **3.71x speedup** with 4 processes (efficiency 92.8%)

## Build
Open `ParallelKNN.vcxproj` in Visual Studio and build.

## Run
- Serial: `ParallelKNN.exe serial`
- OpenMP: `ParallelKNN.exe openmp <threads>`
- MPI: `mpiexec -n <processes> ParallelKNN.exe mpi`

## Data
Place `train.csv` and `pred.csv` at `../../../` relative to the executable, or modify paths in `final.cpp`.

## License
MIT
