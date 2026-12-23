// Exercise the CPU endpoints independently with synthetic or captured raw heads.
#include "Detector.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  bool arm = argc == 5 && std::string(argv[4]) == "--arm-heads";
  if (argc != 4 && !arm)
    return 1;
  std::vector<flint::Region> heads;
  std::vector<int8_t> arena;
  unsigned channels = 64;
  for (unsigned n : {80, 40, 20}) {
    heads.push_back({uint32_t(arena.size()), arm ? channels : 255U, n, n});
    channels *= 2;
    arena.resize(arena.size() + heads.back().size());
  }
  if (std::fread(arena.data(), 1, arena.size(), stdin) != arena.size())
    return 1;
  // A reused arena can contain stale input after the previous frame's heads.
  flint::Region input{uint32_t(arena.size()), 3, 640, 640};
  arena.resize(arena.size() + input.size(), 0x5a);
  flint::Detector detector(argv[1], input, heads);
  auto image = detector.prepare(argv[2], arena.data());
  auto boxes = detector.decode(image, arena.data(), std::stof(argv[3]));
  std::fwrite(arena.data() + input.offset(), 1, input.size(), stdout);
  for (auto &box : boxes) {
    float row[] = {float(box.label), box.score, box.x0, box.y0, box.x1, box.y1};
    std::fwrite(row, sizeof(row), 1, stdout);
  }
}
