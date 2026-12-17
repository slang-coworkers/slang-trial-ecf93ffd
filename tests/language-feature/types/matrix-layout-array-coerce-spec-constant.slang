// An array of matrices whose length is a specialization constant converts to an array with a
// different matrix layout. The length is not known when the shader is compiled, so the elements
// are converted in a loop.

//TEST(compute, vulkan):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-row-major
//TEST(compute, vulkan):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-column-major

[SpecializationConstant]
const int boneCount = 3;

//TEST_INPUT:ubuffer(data=[0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

[numthreads(1, 1, 1)]
void computeMain()
{
    row_major float2x3 rowBones[boneCount];
    for (int i = 0; i < boneCount; i++)
        rowBones[i] = float2x3(i, 1, 2, 3, 4, 10 * i);

    float2x3 plainBones[boneCount] = rowBones;
    column_major float2x3 columnBones[boneCount] = rowBones;

    // CHECK: 20
    outputBuffer[0] = plainBones[2][1][2];
    // CHECK-NEXT: 2
    outputBuffer[1] = columnBones[2][0][0];
}
