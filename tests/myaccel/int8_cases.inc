// Shared ConvCase / Int8ConvCase initializers for native and board tests.
// Exercise second blocks, an interior five-beat stripe, and partial tiles.
{"INT8 1x1 multi-block", 1, 28, 5, 20, 65, 1, 0, 1, -125, 3, 0x3a000000U, -22},
{"INT8 3x3 stride2 inner stripe", 1, 8, 9, 144, 72, 3, 1, 2, -120, -1,
    0x39800000U, 23},
{"INT8 3x3 stride1 odd height", 2, 12, 7, 68, 37, 3, 1, 1, 42, 12,
    0x39800000U, 13},
{"INT8 3x3 width 20", 1, 128, 20, 20, 128, 3, 1, 1, -126, 0, 0x38800000U, 0},
