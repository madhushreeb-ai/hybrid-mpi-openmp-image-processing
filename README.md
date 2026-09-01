# Hybrid MPI-OpenMP Parallel Image Processing

A C program that performs brightness adjustment on a grayscale image using
a combination of MPI (distributed processes) and OpenMP (shared-memory threads).

## Files
- `hybrid_image.c` — main program
- `run_experiments.sh` — script to run all test configurations
- `results.txt` — recorded execution times for each configuration

## How to compile

## How to run

## Experiments performed
- Sequential (1 process, 1 thread)
- OpenMP-only (1 process, varying threads)
- MPI-only (varying processes, 1 thread)
- Hybrid (varying processes × threads)
