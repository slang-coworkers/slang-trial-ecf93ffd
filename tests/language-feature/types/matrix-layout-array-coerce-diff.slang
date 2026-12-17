// Derivatives flow through a conversion between arrays of matrices that differ only in matrix
// layout, in both forward and backward mode.

//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type -Xslang -matrix-layout-row-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type -Xslang -matrix-layout-column-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-row-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-column-major

//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

[Differentiable]
float product(float2x3 x[2])
{
    return x[0][0][1] * x[1][1][2];
}

[Differentiable]
float viaRowMajor(float2x3 a[2])
{
    row_major float2x3 r[2] = a;
    return product(r);
}

[numthreads(1, 1, 1)]
void computeMain()
{
    float2x3 a[2] = { float2x3(1, 2, 3, 4, 5, 6), float2x3(7, 8, 9, 10, 11, 12) };
    float2x3 da[2] = { float2x3(0, 1, 0, 0, 0, 0), float2x3(0, 0, 0, 0, 0, 0) };

    var forward = fwd_diff(viaRowMajor)(diffPair(a, da));
    // CHECK: 24
    outputBuffer[0] = forward.p;
    // CHECK-NEXT: 12
    outputBuffer[1] = forward.d;

    var backward = diffPair(a);
    bwd_diff(viaRowMajor)(backward, 1.0);
    // CHECK-NEXT: 12
    outputBuffer[2] = backward.d[0][0][1];
    // CHECK-NEXT: 2
    outputBuffer[3] = backward.d[1][1][2];
}
