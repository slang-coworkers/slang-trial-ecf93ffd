// A `row_major` / `column_major` array of matrices read from a constant buffer or a structured
// buffer converts to a plain array of the same matrix type, on every target and under either
// layout default.

//TEST:SIMPLE(filecheck=SPIRV): -target spirv -entry main -stage vertex -matrix-layout-row-major
//TEST:SIMPLE(filecheck=SPIRV): -target spirv -entry main -stage vertex -matrix-layout-column-major
//TEST:SIMPLE(filecheck=HLSL-ROW): -target hlsl -entry main -stage vertex -matrix-layout-row-major
//TEST:SIMPLE(filecheck=HLSL): -target hlsl -entry main -stage vertex -matrix-layout-column-major
//TEST:SIMPLE(filecheck=GLSL): -target glsl -entry main -stage vertex -matrix-layout-row-major
//TEST:SIMPLE(filecheck=GLSL): -target glsl -entry main -stage vertex -matrix-layout-column-major
//TEST:SIMPLE(filecheck=METAL): -target metal -entry main -stage vertex -matrix-layout-row-major
//TEST:SIMPLE(filecheck=METAL): -target metal -entry main -stage vertex -matrix-layout-column-major

// SPIRV: OpEntryPoint Vertex %main "main"
// HLSL: float4 main(
// GLSL: void main()
// METAL: vertexOutput_0 main_0(

// Under the row-major default, `bones` and the parameter `b` have the same layout, so the
// conversion folds away and `skin` still reads the constant buffer directly instead of a copy.
// HLSL-ROW: mul(float4({{.*}}), Skin_0.bones_0[
// HLSL-ROW: float4 main(

struct Bones
{
    row_major float4x4 m[2];
}

cbuffer Skin
{
    row_major float4x4 bones[4];
    column_major float4x4 columnBones[2];
    Bones nested;
}

StructuredBuffer<Bones> boneBuffer;

float3 skin(float4x4 b[4], uint i, float3 p)
{
    return mul(float4(p, 1), b[i]).xyz;
}

float4 pick(float4x4 b[2], uint i)
{
    return b[i][0];
}

[shader("vertex")]
float4 main(float3 p : POSITION, uint i : BLENDINDICES) : SV_Position
{
    float4 r = float4(skin(bones, i, p), 1);

    float4x4 local[2] = columnBones;
    r += local[i][1];

    float4x4 fromField[2] = nested.m;
    r += fromField[i][2];

    r += pick(boneBuffer[i].m, i);
    return r;
}
