#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

#define WIDTH 4000
#define HEIGHT 4000

int main(int argc, char *argv[])
{
    int rank, size;
    int rows_per_process;
    int *image = NULL;
    int *local_image = NULL;
    int *result = NULL;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    rows_per_process = HEIGHT / size;

    local_image = (int *)malloc(rows_per_process * WIDTH * sizeof(int));

    if (rank == 0)
    {
        image = (int *)malloc(WIDTH * HEIGHT * sizeof(int));
        result = (int *)malloc(WIDTH * HEIGHT * sizeof(int));

        /* Create grayscale image */
        for (int i = 0; i < WIDTH * HEIGHT; i++)
        {
            image[i] = i % 256;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    /* Distribute image blocks */
    MPI_Scatter(
        image,
        rows_per_process * WIDTH,
        MPI_INT,
        local_image,
        rows_per_process * WIDTH,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    /* OpenMP processes each block */
    #pragma omp parallel for
    for (int i = 0; i < rows_per_process * WIDTH; i++)
    {
        /* Brightness adjustment */
        local_image[i] += 50;

        if (local_image[i] > 255)
            local_image[i] = 255;
    }

    /* Collect processed blocks */
    MPI_Gather(
        local_image,
        rows_per_process * WIDTH,
        MPI_INT,
        result,
        rows_per_process * WIDTH,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);

    double end = MPI_Wtime();

    if (rank == 0)
    {
        printf("Hybrid MPI-OpenMP Image Processing\n");
        printf("Image Size: %d x %d\n", WIDTH, HEIGHT);
        printf("MPI Processes: %d\n", size);
        printf("OpenMP Threads per Process: %d\n", omp_get_max_threads());
        printf("Execution Time: %f seconds\n", end - start);

        free(image);
        free(result);
    }

    free(local_image);

    MPI_Finalize();

    return 0;
}
