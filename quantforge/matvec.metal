// One SIMD group reduces one output row. Lanes load adjacent packed words.
uint row = thread_position_in_grid.x / 32;
uint lane = thread_index_in_simdgroup;
constexpr uint values = 32 / BITS;
constexpr uint mask = (1u << BITS) - 1;
float acc = 0.0f;
for (uint col = lane * values; col < COLS; col += 32 * values) {
    uint idx = row * COLS + col;
    uint packed = words[idx / values];
    float scale = float(scales[idx / GROUP]);
    float offset = float(offsets[idx / GROUP]);
    for (uint i = 0; i < values; ++i) {
        float weight = fma(float(packed & mask), scale, offset);
        acc = fma(weight, float(x[col + i]), acc);
        packed >>= BITS;
    }
}
float result = simd_sum(acc);
if (lane == 0) out[row] = result;
