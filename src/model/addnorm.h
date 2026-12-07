/* Copyright (c) 2026 Gilad Odinak */
/* Layer normalization data structure and functions */
#ifndef ADDNORM_H
#define ADDNORM_H
#include "float.h"
#include "arraytypes.h"

typedef struct lnorm_s {
  int B;           /* Number of input vectors   */
  int D;           /* Input vector dimension    */
  fVec mean;       /* Calculated from input [B] */
  fVec sdev;       /* Calculated from input [B] */
  fArr2D xn;       /* Normalized values [B][D]  */
  fVec beta;       /* Learnable parameter [D]   */
  fVec gamma;      /* Learnable parameter [D]   */
} ADDNORM;

#ifdef __cplusplus
extern "C" {
#endif

/* Creates a normalization layer.
 *
 * Returns:
 *   Pointer to a normalization layer.
 *
 * Note:
 *   The normalization layer need to be further intialized using 
 *   addnorm_init() before it can be used.
 *
 */
ADDNORM* addnorm_create();

/* Initializes a normalization layer.
 *
 * Parameters:
 *   input_dim  - D, dimension of each input vector
 *   batch_size - B, number of input vectors
 *
 * Note:
 *   Initialises gamma=1, beta=0 (identity transform).
 */
void addnorm_init(ADDNORM* l, int input_dim, int batch_size);

/* Frees the memory allocated by addnorm_create() / addnorm_init()
 *
 * Parameters:
 *   l - pointer to the normalization layer layer to free
 */
void addnorm_free(ADDNORM* l);

/* Adds and normalizes each row of x1 and x2, applies learnable gamma/beta,
 * and stores result in y.
 *
 * Parameters:
 *   l - Pointer to the ADDNORM layer
 *   x1 - Input array [B][D]
 *   x2 - Input array [B][D]
 *   y  - Output array [B][D]
 *
 * Reference:
 * Ba, Jimmy Lei, Jamie Ryan Kiros, and Geoffrey E. Hinton. "Layer normalization." (2016)
 * https://arxiv.org/pdf/1607.06450
 */
void addnorm_forward(ADDNORM* l, 
                                   const fArr2D x1_,
                                   const fArr2D x2_,
                                   fArr2D y_);

/* Computes gradient of layer normalization.
 *
 * Parameters:
 *   l  - Pointer to the ADDNORM layer
 *   dy - Gradient of output [B][D]
 *   dx - Gradient w.r.t inputs x1 and x2 [B][D] (output)
 *   dg - Gradient w.r.t gamma [D] (output)
 *   db - Gradient w.r.t beta [D] (output)
 */
void addnorm_backward(ADDNORM* l,
                                    const fArr2D dy_,
                                    fArr2D dx_,
                                    fVec dg,
                                    fVec db);

#ifdef __cplusplus
}
#endif

#endif
