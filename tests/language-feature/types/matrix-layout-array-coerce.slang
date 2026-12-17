// An array of matrices converts to an array of the same length whose matrices differ only in
// matrix layout (`row_major` / `column_major`), the way a single matrix does. The values are
// copied unchanged; only the storage layout of the destination differs.
//
// Each layout default is run so that a conversion either folds away (the two layouts agree once
// the default is filled in) or stays a real element-wise conversion.

//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type -Xslang -matrix-layout-row-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type -Xslang -matrix-layout-column-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-row-major
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-column-major

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

struct Bones
{
    row_major float2x4 m[2];
}

//TEST_INPUT:ubuffer(data=[1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0], stride=64):name=boneBuffer
RWStructuredBuffer<Bones> boneBuffer;

struct Skin
{
    row_major float2x3 bones[2];
}

// Weighs every element by its position, so a transposed or reordered copy changes the result.
float checksum(float2x3 x[2])
{
    float sum = 0;
    for (int i = 0; i < 2; i++)
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 3; c++)
                sum += x[i][r][c] * (i * 6 + r * 3 + c + 1);
    return sum;
}

float nestedChecksum(float2x3 x[2][2])
{
    return checksum(x[0]) + 2 * checksum(x[1]);
}

float lastElement<let N : int>(float2x3 x[N])
{
    return x[N - 1][1][2] + N;
}

func modernChecksum(x: row_major float2x3[2]) -> float
{
    return checksum(x);
}

float checksum4(float2x4 x[2])
{
    float sum = 0;
    for (int i = 0; i < 2; i++)
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 4; c++)
                sum += x[i][r][c] * (i * 8 + r * 4 + c + 1);
    return sum;
}

// Long enough to be converted in a loop rather than element by element.
float weighLong(float2x3 x[20])
{
    float sum = 0;
    for (int i = 0; i < 20; i++)
        sum += x[i][1][2] * (i + 1);
    return sum;
}

float firstElement(float2x3 x[])
{
    return x[0][0][0] + x[1][1][2];
}

[numthreads(1, 1, 1)]
void computeMain()
{
    float2x3 m0 = float2x3(1, 2, 3, 4, 5, 6);
    float2x3 m1 = float2x3(7, 8, 9, 10, 11, 12);
    float2x3 plain[2] = { m0, m1 };

    row_major float2x3 rowArray[2] = { m0, m1 };
    // CHECK: 650
    outputBuffer[0] = checksum(rowArray);

    column_major float2x3 columnArray[2] = { m0, m1 };
    float2x3 fromColumn[2] = columnArray;
    // CHECK-NEXT: 650
    outputBuffer[1] = checksum(fromColumn);

    Skin skin;
    skin.bones = plain;
    float2x3 fromField[2] = skin.bones;
    // CHECK-NEXT: 650
    outputBuffer[2] = checksum(fromField);

    row_major float2x3 assigned[2];
    assigned = plain;
    // CHECK-NEXT: 650
    outputBuffer[3] = checksum(assigned);

    // Nested arrays convert element by element.
    row_major float2x3 nested[2][2] = { { m0, m1 }, { m1, m0 } };
    // CHECK-NEXT: 1518
    outputBuffer[4] = nestedChecksum(nested);

    // The array length of a generic parameter is still inferred.
    // CHECK-NEXT: 14
    outputBuffer[5] = lastElement(rowArray);

    // CHECK-NEXT: 650
    outputBuffer[6] = modernChecksum(plain);

    column_major float2x3 roundTrip[2] = rowArray;
    // CHECK-NEXT: 650
    outputBuffer[7] = checksum(roundTrip);

    // CHECK-NEXT: 13
    outputBuffer[8] = firstElement(rowArray);

    // Read from `row_major` storage, element by element.
    // CHECK-NEXT: 1496
    outputBuffer[9] = checksum4(boneBuffer[0].m);

    row_major float2x3 longArray[20];
    for (int i = 0; i < 20; i++)
        longArray[i] = float2x3(0, 0, 0, 0, 0, i);
    // CHECK-NEXT: 2660
    outputBuffer[10] = weighLong(longArray);
}
