/* Copyright (c) 2026 Gilad Odinak */
/* Unit tests for masked mean pooling and the bidirectional encoder */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mem.h"
#include "float.h"
#include "random.h"
#include "transformer.h"
#include "pooling.h"
#include "encoder.h"
#include "dense.h"
#include "loss.h"
#include "linear.h"

static int failures = 0;

/* Compares arrays, including checks for non-finite results. */
static void check_array(const char* name, const float* actual,
                         const float* expected, int n, float tol)
{
    for (int i = 0; i < n; i++) {
        if (!isfinite(actual[i]) || !isfinite(expected[i]) ||
                fabsf(actual[i] - expected[i]) > tol) {
            printf("FAIL: %s[%d] = %g, expected %g\n",name,i,
                   actual[i],expected[i]);
            failures++;
            return;
        }
    }
    printf("PASS: %s\n",name);
}

/* Tests pooling values and gradients with and without a mask.
 * Includes nonzero masked inputs, internal padding and an empty sequence.
 */
static void test_pooling(void)
{
    enum { B = 3, T = 3, D = 2 };
    float X[B*T][D] = {{1,3},{90,99},{5,7},
                       {2,4},{4,6},{6,8},{9,9},{8,8},{7,7}};
    int mask[B*T] = {1,0,1,1,1,1,0,0,0};
    float Y[B][D], dX[B*T][D];
    float dY[B][D] = {{2,4},{3,6},{8,10}};
    const float expected[B][D] = {{3,5},{4,6},{0,0}};
    const float dExpected[B*T][D] = {{1,2},{0,0},{1,2},
                                  {1,2},{1,2},{1,2},{0,0},{0,0},{0,0}};
    const float expected_unmasked[B][D] = {{32,109.0f/3},{4,6},{8,8}};
    const float dExpected_unmasked[B*T][D] = {{2.0f/3,4.0f/3},{2.0f/3,4.0f/3},
        {2.0f/3,4.0f/3},{1,2},{1,2},{1,2},
        {8.0f/3,10.0f/3},{8.0f/3,10.0f/3},{8.0f/3,10.0f/3}};
    fArr2D Xnn = nnallocmem(B*T,D,float);
    fArr2D Ynn = nnallocmem(B,D,float);
    fArr2D dYnn = nnallocmem(B,D,float);
    fArr2D dXnn = nnallocmem(B*T,D,float);
    iVec masknn = nnallocmem(B*T,1,int);
    nnfltcpy(Xnn,X,B*T*D);
    nnfltcpy(dYnn,dY,B*D);
    nnmemcpy(masknn,mask,sizeof(mask));

    masked_mean_pool(Xnn,masknn,Ynn,B,T,D);
    nnfltcpy(Y,Ynn,B*D);
    check_array("masked pooling",(float*)Y,(const float*)expected,B*D,1e-5f);
    d_masked_mean_pool(dYnn,masknn,dXnn,B,T,D);
    nnfltcpy(dX,dXnn,B*T*D);
    check_array("masked pooling gradient",(float*)dX,(const float*)dExpected,B*T*D,1e-5f);

    masked_mean_pool(Xnn,NULL,Ynn,B,T,D);
    nnfltcpy(Y,Ynn,B*D);
    check_array("unmasked pooling",(float*)Y,(const float*)expected_unmasked,B*D,1e-5f);
    d_masked_mean_pool(dYnn,NULL,dXnn,B,T,D);
    nnfltcpy(dX,dXnn,B*T*D);
    check_array("unmasked pooling gradient",(float*)dX,
                (const float*)dExpected_unmasked,B*T*D,1e-5f);
    nnfreemem(Xnn);
    nnfreemem(Ynn);
    nnfreemem(dYnn);
    nnfreemem(dXnn);
    nnfreemem(masknn);
}

/* Creates an encoder with dropout disabled. */
static ENCODER* make_encoder(int V,int B,int T,int E,int H,int Dff,int N,
                             int training,char optimizer)
{
    ENCODER* l = encoder_create(H,T,E,Dff,N,0);
    encoder_init(l,V,B,training,0.0,optimizer);
    return l;
}

/* Copies parameters between encoders with matching weight dimensions.
 * Their sequence lengths and training-buffer allocations may differ.
 */
static void copy_weights(ENCODER* dst, const ENCODER* src)
{
    const int E = src->E, Dff = src->Dff;
    nnfltcpy(dst->emb->Wx,src->emb->Wx,src->V*E);
    for (int i = 0; i < src->N; i++) {
        TRANSFORMER* a = dst->tr[i].transformer;
        TRANSFORMER* b = src->tr[i].transformer;
        nnfltcpy(a->mha->Wq,b->mha->Wq,E*E);
        nnfltcpy(a->mha->Wk,b->mha->Wk,E*E);
        nnfltcpy(a->mha->Wv,b->mha->Wv,E*E);
        nnfltcpy(a->mha->Wo,b->mha->Wo,E*E);
        nnfltcpy(a->ffn1->Wx,b->ffn1->Wx,E*Dff);
        nnfltcpy(a->ffn2->Wx,b->ffn2->Wx,Dff*E);
        nnfltcpy(a->norm1->gamma,b->norm1->gamma,E);
        nnfltcpy(a->norm1->beta,b->norm1->beta,E);
        nnfltcpy(a->norm2->gamma,b->norm2->gamma,E);
        nnfltcpy(a->norm2->beta,b->norm2->beta,E);
    }
}

/* Checks pooled output against the mean of the final layer activations. */
static void test_encoder_forward(ENCODER* l)
{
    const int B = l->B, T = l->T, E = l->E;
    float h[B][E], Y[B][E], X[B*T][E];
    nnfltcpy(h,encoder_forward(l,0),B*E);
    nnfltcpy(X,l->acts[l->N],B*T*E);
    fltclr(Y,B*E);
    for (int b = 0; b < B; b++) {
        int cnt = 0;
        for (int t = 0; t < T; t++) {
            if (l->ids[b*T+t] == l->padinx) continue;
            cnt++;
            for (int d = 0; d < E; d++) Y[b][d] += X[b*T+t][d];
        }
        if (cnt)
            for (int d = 0; d < E; d++) Y[b][d] /= cnt;
    }
    check_array("encoder pooled output",(float*)h,(float*)Y,B*E,1e-5f);
    float zero[E];
    fltclr(zero,E);
    check_array("encoder empty sequence",h[B-1],zero,E,1e-5f);
}

/* Checks attention mode and batch independence through encoder_forward. */
static void test_encoder_attention(ENCODER* l)
{
    const int B = l->B, E = l->E;
    float h[B][E], Y[B][E], first[E], changed[E];
    nnfltcpy(h,encoder_forward(l,0),B*E);
    nnfltcpy(first,l->acts[l->N],E);
    int old = l->ids[2];
    l->ids[2] = l->V - 1;
    nnfltcpy(Y,encoder_forward(l,0),B*E);
    nnfltcpy(changed,l->acts[l->N],E);
    l->ids[2] = old;
    float diff = 0;
    for (int d = 0; d < E; d++) diff += fabsf(first[d]-changed[d]);
    if (!isfinite(diff) || diff <= 1e-5f) {
        printf("FAIL: encoder attention mode, difference %g\n",diff);
        failures++;
    } else printf("PASS: encoder attention mode\n");
    check_array("encoder batch independence",Y[1],h[1],E,1e-5f);
}

/* Compares outputs with inference buffers and extended right padding. */
static void test_encoder_inference(ENCODER* l)
{
    const int B = l->B, T = l->T, E = l->E;
    float h[B][E], Y[B][E];
    nnfltcpy(h,encoder_forward(l,0),B*E);
    ENCODER* inf = make_encoder(l->V,B,T,E,l->H,l->Dff,l->N,0,'a');
    copy_weights(inf,l);
    memcpy(inf->ids,l->ids,B*T*sizeof(int));
    nnfltcpy(Y,encoder_forward(inf,0),B*E);
    check_array("inference-only encoder",(float*)Y,(float*)h,B*E,1e-5f);
    encoder_free(inf);

    ENCODER* padded = make_encoder(l->V,B,T+2,E,l->H,l->Dff,l->N,0,'a');
    copy_weights(padded,l);
    for (int b = 0; b < B; b++)
        memcpy(padded->ids+b*padded->T,l->ids+b*T,T*sizeof(int));
    nnfltcpy(Y,encoder_forward(padded,0),B*E);
    check_array("extra right padding",(float*)Y,(float*)h,B*E,5e-5f);
    encoder_free(padded);
}

/* Scalar objective L = sum(dy * h). */
static double encoder_loss(ENCODER* l, const float* dy)
{
    const int n = l->B*l->E;
    float h[n];
    nnfltcpy(h,encoder_forward(l,0),n);
    double loss = 0;
    for (int i = 0; i < n; i++) loss += (double)h[i]*dy[i];
    return loss;
}

/* Compares analytic gradients with central finite differences.
 * Tests all entries of each supplied parameter array. Weights are restored
 * after each perturbation. Sparse untouched embedding rows are excluded.
 */
static void check_gradient(ENCODER* l, const char* name, float* w,
                           const float* g, int n, const float* dy)
{
    const float EPS = 1e-3f;
    float grad[n];
    nnfltcpy(grad,g,n);
    float maxerr = 0;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        float old, plus, minus;
        nnfltcpy(&old,w+i,1);
        plus = old+EPS; minus = old-EPS;
        nnfltcpy(w+i,&plus,1);
        double lp = encoder_loss(l,dy);
        nnfltcpy(w+i,&minus,1);
        double lm = encoder_loss(l,dy);
        nnfltcpy(w+i,&old,1);
        double numerical = (lp-lm)/((double)plus-minus);
        double err = fabs(numerical-grad[i]);
        if (err > maxerr) maxerr = err;
        if (!isfinite(numerical) || !isfinite(grad[i]) ||
                err > 0.003 + 0.02*fabs(numerical)) {
            if (!bad) printf("FAIL: %s[%d], analytic %g, numerical %g\n",
                             name,i,grad[i],numerical);
            bad++;
        }
    }
    if (bad) failures++;
    printf("%s: %s (%d/%d, max absolute error %g)\n",
           bad ? "FAIL" : "PASS",name,n-bad,n,maxerr);
}

/* Checks gradients through pooling, transformer layers and embeddings. */
static void test_encoder_backward(ENCODER* l)
{
    const int B = l->B, E = l->E, n = B*E;
    float dy[n], after[n];
    for (int i = 0; i < n; i++) dy[i] = ((i*7)%13-6)*0.1f;
    fArr2D dYnn = nnallocmem(B,E,float);
    nnfltcpy(dYnn,dy,n);
    encoder_forward(l,1);
    encoder_backward(l,dYnn);
    nnfltcpy(after,dYnn,n);
    check_array("upstream gradient unchanged",after,dy,n,1e-5f);
    float pad[E], zero[E];
    fltclr(zero,E);
    nnfltcpy(pad,l->emb->gWx,E);
    check_array("PAD embedding gradient",pad,zero,E,1e-5f);
    /* Tokens 1 through 6 occur in the test batch. */
    check_gradient(l,"embedding weights",(float*)l->emb->Wx+E,
                   (float*)l->emb->gWx+E,6*E,dy);
    for (int i = 0; i < l->N; i++) {
        TRANSFORMER* t = l->tr[i].transformer;
        printf("Transformer %d\n",i);
        check_gradient(l,"Wv row 0",(float*)t->mha->Wv,(float*)t->mha->gWv,E,dy);
        check_gradient(l,"gamma2",t->norm2->gamma,t->dg2,E,dy);
    }
    nnfreemem(dYnn);
}

/* Computes squared error and its gradient, excluding all-padding sequences. */
static double squared_loss(ENCODER* l,const float* target,float* dy,int training)
{
    const int B = l->B, T = l->T, E = l->E;
    float h[B*E];
    nnfltcpy(h,encoder_forward(l,training),B*E);
    double loss = 0;
    for (int b = 0; b < B; b++)
        for (int d = 0; d < E; d++) {
            int i = b*E+d;
            dy[i] = l->ids[b*T] == l->padinx ? 0 : h[i]-target[i];
            loss += 0.5*(double)dy[i]*dy[i];
        }
    return loss;
}

/* Checks a weight update and preservation of the PAD embedding. */
static void test_encoder_update(ENCODER* l)
{
    const int B = l->B, E = l->E, n = B*E;
    float target[n], dy[n], pad[E], before_pad[E];
    fArr2D dYnn = nnallocmem(B,E,float);
    for (int i = 0; i < n; i++) target[i] = ((i*3)%7-3)*0.2f;
    nnfltcpy(before_pad,l->emb->Wx,E);
    double before = squared_loss(l,target,dy,1);
    nnfltcpy(dYnn,dy,n);
    encoder_backward(l,dYnn);
    encoder_update(l,0.0001f,0.0f,1);
    double after = squared_loss(l,target,dy,0);
    int ok = isfinite(before) && isfinite(after) && after < before;
    printf("%s: optimizer %c, loss %g -> %g\n",ok ? "PASS" : "FAIL",
           l->optimizer,before,after);
    if (!ok) failures++;
    nnfltcpy(pad,l->emb->Wx,E);
    check_array("PAD embedding unchanged",pad,before_pad,E,1e-5f);
    nnfreemem(dYnn);
}

void smoke_test(void)
{
    const int V = 8, B = 3, T = 4, E = 8, H = 2, Dff = 16, N = 2;
    const int ids[3][4] = {{1,2,1,0},{3,4,5,6},{0,0,0,0}};
    test_pooling();
    ENCODER* l = make_encoder(V,B,T,E,H,Dff,N,1,'a');
    memcpy(l->ids,ids,sizeof(ids));
    test_encoder_forward(l);
    test_encoder_attention(l);
    test_encoder_inference(l);
    test_encoder_backward(l);
    encoder_free(l);
    for (int i = 0; i < 2; i++) {
        l = make_encoder(V,B,T,E,H,Dff,N,1,i == 0 ? 'l' : 'a');
        memcpy(l->ids,ids,sizeof(ids));
        test_encoder_update(l);
        encoder_free(l);
    }
}

/* Generates pairs of sequences with identical tokens and opposite order
 * of tokens 1 and 2. Tokens 3 through V-1 are fillers; 0 is padding.
 * Sequence lengths range from 3 to T.
 */
static void make_batch(ENCODER* l,float* target)
{
    const int B = l->B, T = l->T, V = l->V;
    for (int b = 0; b < B; b += 2) {
        int len = 3 + (int)urand(0,T-2);
        if (len > T) len = T;
        int a = (int)urand(0,len-1);
        if (a == len-1) a--;
        int z = a + 1 + (int)urand(0,len-a-1);
        if (z == len) z--;
        int* x = l->ids+b*T;
        int* y = x+T;
        for (int t = 0; t < T; t++)
            x[t] = t < len ? 3+(int)urand(0,V-3) : 0;
        for (int t = 0; t < len; t++)
            if (x[t] == V) x[t]--;
        x[a] = 1; x[z] = 2;
        memcpy(y,x,T*sizeof(int));
        y[a] = 2; y[z] = 1;
        target[b*2] = 1; target[b*2+1] = 0;
        target[(b+1)*2] = 0; target[(b+1)*2+1] = 1;
    }
}

/* Trains a sequence classifier to predict the order of tokens 1 and 2. */
void training_test(void)
{
    printf("Test: encoder sequence classification\n");
    const int V = 8, B = 32, T = 6, E = 32, H = 4, Dff = 64, N = 2;
    const int epochs = 40, batches = 25, eval_batches = 16, K = 2;
    const float lr = 0.001f;
    ENCODER* l = make_encoder(V,B,T,E,H,Dff,N,1,'a');
    DENSE* out = dense_create(K,"Softmax",0);
    dense_init(out,E,B,1);
    fArr2D dYnn = nnallocmem(B,K,float);
    fArr2D dh = nnallocmem(B,E,float);
    fArr2D ytnn = nnallocmem(B,K,float);
    float yt[B][K], yp[B][K];
    int step = 0;
    for (int epoch = 0; epoch < epochs; epoch++) {
        double loss = 0;
        for (int b = 0; b < batches; b++) {
            make_batch(l,(float*)yt);
            fArr2D h = encoder_forward(l,1);
            fArr2D y = dense_forward(out,h,B,0);
            nnfltcpy(ytnn,yt,B*K);
            loss += cross_entropy_loss(y,ytnn,B,K);
            dLdy_cross_entropy_loss(y,ytnn,dYnn,B,K);
            dense_backward(out,dYnn,h,dh,B,0);
            encoder_backward(l,dh);
            linear_update(out->Wx,out->gWx,E,K,0.05f,0);
            encoder_update(l,lr,0.0f,++step);
        }
        printf("epoch %3d loss %9.5f\r",epoch + 1,loss / (B*batches));
    }
    printf("\n");
    int correct = 0;
    for (int b = 0; b < eval_batches; b++) {
        make_batch(l,(float*)yt);
        fArr2D h = encoder_forward(l,0);
        nnfltcpy(yp,dense_forward(out,h,B,0),B*K);
        for (int i = 0; i < B; i++)
            if (isfinite(yp[i][0]) && isfinite(yp[i][1]) &&
                    (yp[i][1] > yp[i][0]) == (yt[i][1] > yt[i][0]))
                correct++;
    }
    float acc = 100.0f*correct/(B*eval_batches);
    printf("Accuracy: %d / %d (%.1f%%)\n",correct,B*eval_batches,acc);
    if (acc < 95) {
        printf("FAIL: encoder sequence classification\n");
        failures++;
    } else printf("PASS\n");
    nnfreemem(dYnn);
    nnfreemem(dh);
    nnfreemem(ytnn);
    dense_free(out);
    encoder_free(l);
}

int main(void)
{
//  unsigned int seed = 42; // 1782848145 1550305486
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME,&ts);
    unsigned int seed = (unsigned int)(ts.tv_sec ^ ts.tv_nsec);
    printf("seed %u\n",seed);
    init_lrng(seed);

    smoke_test();
    training_test();
    printf("\n%d failed test(s)\n",failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
