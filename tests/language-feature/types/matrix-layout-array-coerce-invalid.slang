// Only the matrix layout may differ: arrays of different lengths, or of matrices with a different
// shape, still do not convert.

//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK):

void takeTwo(float2x3 x[2]) {}

void takeTransposed(float3x2 x[2]) {}

void test()
{
    row_major float2x3 three[3];
    takeTwo(three);
//CHECK:    ^^^^^ type mismatch in expression
//CHECK:    ^^^^^ expected an expression of type 'matrix<float,2,3>[2]', got 'matrix<float,2,3>[3]'

    row_major float2x3 two[2];
    takeTransposed(two);
//CHECK:           ^^^ type mismatch in expression
//CHECK:           ^^^ expected an expression of type 'matrix<float,3,2>[2]', got 'matrix<float,2,3>[2]'
}
