#pragma once

#include <ATen/Tensor.h>

void pack_trellis
(
    at::Tensor packed,
    at::Tensor unpacked,
    int64_t K
);

void unpack_trellis
(
    at::Tensor unpacked,
    at::Tensor packed,
    int64_t K
);

void pack_trellis_frac
(
    at::Tensor packed,
    at::Tensor unpacked,
    int ka,
    int64_t mask
);

void unpack_trellis_frac
(
    at::Tensor unpacked,
    at::Tensor packed,
    int ka,
    int64_t mask
);

void pack_signs
(
    at::Tensor packed,
    at::Tensor unpacked
);
