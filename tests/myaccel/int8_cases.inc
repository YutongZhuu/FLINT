// Shared ConvCase / Int8ConvCase initializers for native and board tests.
// Cover each stripe size, multiple channel blocks and partial tiles.
{"INT8 1x1 max weight block", 1, 512, 1, 20, 256, 1, 0, 1, 17, -8, 0x38800000U, 4},
{"INT8 1x1 32-pixel stripe", 1, 12, 3, 12, 73, 1, 0, 1, -42, 7, 0x3a000000U, 8},
{"INT8 1x1 multi-block", 2, 28, 5, 20, 265, 1, 0, 1, -125, 3, 0x3a000000U, -22},
{"INT8 3x3 stride2 inner stripe", 1, 8, 9, 144, 72, 3, 1, 2, -120, -1,
    0x39800000U, 23},
{"INT8 3x3 stride1 odd height", 2, 12, 7, 68, 37, 3, 1, 1, 42, 12,
    0x39800000U, 13},
{"INT8 3x3 medium block", 1, 64, 5, 36, 129, 3, 1, 1, 12, -7, 0x38800000U, 8},
{"INT8 3x3 width 20", 1, 128, 20, 20, 128, 3, 1, 1, -126, 0, 0x38800000U, 0},
{"INT8 6x6 multi-stripe", 1, 3, 12, 136, 17, 6, 2, 2, -113, 9, 0x39800000U, 5},
