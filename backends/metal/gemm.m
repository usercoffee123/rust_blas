#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <string.h>

typedef struct {
    size_t m, n, k;
    int transpose_a, transpose_b;
    float alpha, beta;
} GemmKey;

static bool same_operation(GemmKey a, GemmKey b) {
    return a.m == b.m && a.n == b.n && a.k == b.k &&
           a.transpose_a == b.transpose_a && a.transpose_b == b.transpose_b &&
           a.alpha == b.alpha && a.beta == b.beta;
}

@interface BLASRustMetalContext : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    MPSMatrix *left;
    MPSMatrix *right;
    MPSMatrix *output;
    MPSMatrixMultiplication *operation;
    GemmKey key;
}
@end

@implementation BLASRustMetalContext
@end

void *blas_rust_metal_create(void) {
    @autoreleasepool {
        @try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device || !device.hasUnifiedMemory || !MPSSupportsMTLDevice(device)) {
                return NULL;
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            if (!queue) {
                return NULL;
            }
            BLASRustMetalContext *context = [BLASRustMetalContext new];
            if (!context) {
                return NULL;
            }
            context->device = device;
            context->queue = queue;
            return (__bridge_retained void *)context;
        } @catch (NSException *exception) {
            (void)exception;
            return NULL;
        }
    }
}

void blas_rust_metal_destroy(void *context) {
    @autoreleasepool {
        (void)(__bridge_transfer BLASRustMetalContext *)context;
    }
}

static MPSMatrix *matrix_for(id<MTLDevice> device, MPSMatrix *old, size_t rows,
                             size_t cols) {
    if (old && old.rows == rows && old.columns == cols) {
        return old;
    }

    // Reject ill-sized buffers before creating Apple descriptors, including
    // overflow from the larger recommended row stride.
    size_t max = device.maxBufferLength;
    if (cols > max / sizeof(float)) {
        return nil;
    }
    size_t row_bytes = [MPSMatrixDescriptor rowBytesForColumns:cols
                                                     dataType:MPSDataTypeFloat32];
    if (!row_bytes || row_bytes < cols * sizeof(float) || row_bytes % sizeof(float) ||
        rows > max / row_bytes) {
        return nil;
    }
    size_t bytes = rows * row_bytes;
    id<MTLBuffer> buffer = old.data;
    if (!buffer || buffer.length < bytes) {
        buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (!buffer) {
        return nil;
    }
    MPSMatrixDescriptor *descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                            columns:cols
                                                                           rowBytes:row_bytes
                                                                           dataType:MPSDataTypeFloat32];
    if (!descriptor) {
        return nil;
    }
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
}

static void copy_rows(float *dst, size_t dst_stride, const float *src, size_t src_stride,
                      size_t rows, size_t cols) {
    size_t row_bytes = cols * sizeof(float);
    if (dst_stride == cols && src_stride == cols) {
        memcpy(dst, src, rows * row_bytes);
    } else {
        for (size_t row = 0; row < rows; ++row) {
            memcpy(dst + row * dst_stride, src + row * src_stride, row_bytes);
        }
    }
}

int blas_rust_metal_gemm(void *context, size_t m, size_t n, size_t k, size_t lda,
                         size_t ldb, size_t ldc, int transpose_a, int transpose_b,
                         float alpha, float beta, const float *a, const float *b, float *c) {
    @autoreleasepool {
        BLASRustMetalContext *work = (__bridge BLASRustMetalContext *)context;
        @try {
            size_t ar = transpose_a ? k : m, ac = transpose_a ? m : k;
            size_t br = transpose_b ? n : k, bc = transpose_b ? k : n;
            MPSMatrix *left = matrix_for(work->device, work->left, ar, ac);
            MPSMatrix *right = matrix_for(work->device, work->right, br, bc);
            MPSMatrix *output = matrix_for(work->device, work->output, m, n);
            if (!left || !right || !output) {
                return 0;
            }
            GemmKey key = {m, n, k, transpose_a, transpose_b, alpha, beta};
            if (!work->operation || !same_operation(work->key, key)) {
                MPSMatrixMultiplication *operation =
                    [[MPSMatrixMultiplication alloc] initWithDevice:work->device
                                                     transposeLeft:transpose_a != 0
                                                    transposeRight:transpose_b != 0
                                                         resultRows:m
                                                      resultColumns:n
                                                     interiorColumns:k
                                                               alpha:alpha
                                                                beta:beta];
                if (!operation) {
                    return 0;
                }
                work->operation = operation;
                work->key = key;
            }
            work->left = left;
            work->right = right;
            work->output = output;
            float *a_gpu = left.data.contents, *b_gpu = right.data.contents;
            float *c_gpu = output.data.contents;
            id<MTLCommandBuffer> command = [work->queue commandBuffer];
            if (!a_gpu || !b_gpu || !c_gpu || !command) {
                return 0;
            }
            size_t a_stride = left.rowBytes / sizeof(float);
            size_t b_stride = right.rowBytes / sizeof(float);
            size_t c_stride = output.rowBytes / sizeof(float);
            copy_rows(a_gpu, a_stride, a, lda, ar, ac);
            copy_rows(b_gpu, b_stride, b, ldb, br, bc);
            if (beta == 0.0f) {
                // Overwrite mode must ignore the caller's C, including NaNs.
                // Clear recycled staging so old GPU results cannot affect it either.
                memset(c_gpu, 0, m * output.rowBytes);
            } else {
                copy_rows(c_gpu, c_stride, c, ldc, m, n);
            }

            [work->operation encodeToCommandBuffer:command
                                        leftMatrix:left
                                       rightMatrix:right
                                      resultMatrix:output];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                return 0;
            }
            copy_rows(c, ldc, c_gpu, c_stride, m, n);
            return 1;
        } @catch (NSException *exception) {
            (void)exception;
            // No host writes happen until completion. Drop cached resources
            // rather than reusing them if a submitted command failed to wait.
            work->left = nil;
            work->right = nil;
            work->output = nil;
            work->operation = nil;
            return 0;
        }
    }
}
