// Iterate in packed order so all lanes in a SIMD group share a precision.
// Scatter one scalar per row directly to its original output position.
uint row = thread_position_in_grid.x / 32;
uint lane = thread_index_in_simdgroup;
float acc = 0.0f;
if (row < LOW_ROWS) {
    for (uint col = lane * 8; col < COLS; col += 256) {
        uint idx = row * COLS + col;
        uint word = low_words[idx / 8];
        float scale = float(low_scales[idx / GROUP]);
        float offset = float(low_offsets[idx / GROUP]);
        for (uint i = 0; i < 8; ++i) {
            acc = fma(fma(float(word & 15u), scale, offset), float(x[col+i]), acc);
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
            acc = fma(fma(float(word & 255u), scale, offset), float(x[col+i]), acc);
            word >>= 8;
        }
    }
}
float result = simd_sum(acc);
if (lane == 0) out[destinations[row]] = result;
