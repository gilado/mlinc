/* Copyright (c) 2026 Gilad Odinak */
/* Basic CUDA operations for manipulation floating point numbers */
#include "float.h"
#include "cuflt.h"

#define THDCNT 256

static __global__ void cufltadd_kernel(float* d, const float* s, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        d[i] += s[i];
}

/* Adds an array of n floats to another array.
 *
 * Parameters:
 *   d : Pointer to the destination array, updated in place.
 *   s : Pointer to the source array.
 *   n : Number of elements to add.
 *
 * Both arrays must reside in device memory and must not overlap.
 */
extern "C" void cufltadd(void* restrict d, const void* restrict s, int n)
{
    if (n <= 0) return;
    int blocks = (n + THDCNT - 1) / THDCNT;
    cufltadd_kernel<<<blocks,THDCNT,0,cuda_stream()>>>(
        (float*) d,(const float*) s,n);
}
