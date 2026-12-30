// Tile across output rows. Each lane loads one packed word's worth of
// activations once and reuses them across ROW_TILE independent dot products.
constexpr uint width = 32 / BITS;
constexpr uint mask = (1u << BITS) - 1;
uint first = (thread_position_in_grid.x / 32) * ROW_TILE;
uint lane = thread_index_in_simdgroup;
float accum[ROW_TILE] = {};
for (uint col = lane * width; col < COLS; col += 32 * width) {
    float4 a[width / 4];
    for (uint j = 0; j < width / 4; ++j) {
        uint base = col + 4*j;
        a[j] = float4(x[base], x[base+1], x[base+2], x[base+3]);
    }
    for (uint r = 0; r < ROW_TILE; ++r) {
        if (first + r >= ROWS) break;
        uint idx = (first + r) * COLS + col;
        uint word = words[idx / width];
        float scale = float(scales[idx / GROUP]);
        float offset = float(offsets[idx / GROUP]);
        for (uint j = 0; j < width / 4; ++j) {
            uint4 shifts = uint4(0, 1, 2, 3) * BITS + j * 4 * BITS;
            float4 codes = float4((uint4(word) >> shifts) & mask);
            accum[r] += dot(a[j], fma(codes, float4(scale), float4(offset)));
        }
    }
}
for (uint r = 0; r < ROW_TILE; ++r) {
    float result = simd_sum(accum[r]);
    if (lane == 0 && first + r < ROWS) out[first + r] = result;
}
