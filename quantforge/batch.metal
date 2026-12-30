// A SIMD group loads one packed row once for up to eight input vectors.
// Keep the width and shift constant inside each precision-specific loop.
uint group_id = thread_position_in_grid.x / 32;
uint row = group_id % ROWS;
uint start = (group_id / ROWS) * VECTORS;
uint lane = thread_index_in_simdgroup;
float acc[VECTORS] = {};
if (row < LOW_ROWS) {
    for (uint col = lane * 8; col < COLS; col += 256) {
        uint idx = row * COLS + col;
        uint word = low_words[idx / 8];
        float scale = float(low_scales[idx / GROUP]);
        float offset = float(low_offsets[idx / GROUP]);
        for (uint i = 0; i < 8; ++i) {
            float weight = fma(float(word & 15u), scale, offset);
            for (uint j = 0; j < VECTORS; ++j) {
                if (BATCH % VECTORS == 0 || start + j < BATCH) {
                    acc[j] = fma(weight, float(x[(start + j) * COLS + col + i]), acc[j]);
                }
            }
            word >>= 4;
        }
    }
} else {
    for (uint col = lane * 4; col < COLS; col += 128) {
        uint idx = (row - LOW_ROWS) * COLS + col;
        uint word = high_words[idx / 4];
        float scale = float(high_scales[idx / GROUP]);
        float offset = float(high_offsets[idx / GROUP]);
        for (uint i = 0; i < 4; ++i) {
            float weight = fma(float(word & 255u), scale, offset);
            for (uint j = 0; j < VECTORS; ++j) {
                if (BATCH % VECTORS == 0 || start + j < BATCH) {
                    acc[j] = fma(weight, float(x[(start + j) * COLS + col + i]), acc[j]);
                }
            }
            word >>= 8;
        }
    }
}
for (uint j = 0; j < VECTORS; ++j) {
    float result = simd_sum(acc[j]);
    if (lane == 0 && start + j < BATCH) {
        out[(start + j) * ROWS + destinations[row]] = result;
    }
}
