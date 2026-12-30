// Each row lookup addresses the stacked INT4 partition followed by INT8.
// Read the gate and up rows independently, even when their bit widths differ.
uint i = thread_position_in_grid.x;
uint batch = i / WIDTH;
uint col = i % WIDTH;
uint g = order[col];
uint u = order[WIDTH + col];
half gate = g < LOW ? lo[batch * LOW + g] : hi[batch * HIGH + g - LOW];
half up = u < LOW ? lo[batch * LOW + u] : hi[batch * HIGH + u - LOW];
// Stable sigmoid, with the same sign split as MLX.
half small = 1 / (1 + metal::precise::exp(metal::abs(gate)));
half sigmoid = gate < 0 ? small : 1 - small;
out[i] = (gate * sigmoid) * up;
