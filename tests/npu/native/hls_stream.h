#pragma once

// Sequential C simulation runs each producer to completion before the next
// process starts. Check the token contract here. RTL simulation checks stalls.
#include <cassert>
#include <deque>

namespace hls {
template<class T>
class stream {
  std::deque<T> queue;
public:
  ~stream() { assert(queue.empty()); }
  void write(const T &item) { queue.push_back(item); }
  T read() {
    assert(!queue.empty());
    T item = queue.front();
    queue.pop_front();
    return item;
  }
};
}
