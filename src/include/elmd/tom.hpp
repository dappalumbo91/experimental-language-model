// elmd/tom.hpp -- multi-hop (nested) belief tracker for Theory-of-Mind style queries, after the per-agent
// belief state m_t^j of science_of_learning.pdf: "a1 believes a2 believes ... obj is at loc".
// Update rule (common-observation): an event is seen by the agents present; a chain of agents [a1..ak]
// is updated only if every agent in the chain is present (each sees the event and sees the others see it).
// Chains that were never updated report -1 (unknown).
#pragma once
#include <map>
#include <vector>

namespace elmd {

class NestedBeliefTracker {
 public:
  explicit NestedBeliefTracker(int max_depth = 3) : max_depth_(max_depth) {}
  int add_agent() {
    present_.push_back(true);
    return int(present_.size()) - 1;
  }
  int add_object() {
    world_.push_back(-1);
    return int(world_.size()) - 1;
  }
  void set_present(int agent, bool p) { present_[agent] = p; }
  void move(int obj, int loc) {
    world_[obj] = loc;
    std::vector<int> present;
    for (int a = 0; a < int(present_.size()); ++a)
      if (present_[a]) present.push_back(a);
    std::vector<int> chain;
    update_chains(present, obj, loc, chain);
  }
  int world(int obj) const { return world_[obj]; }
  int belief(const std::vector<int>& chain, int obj) const {
    auto key = chain;
    key.push_back(-1 - obj);
    auto it = b_.find(key);
    return it == b_.end() ? -1 : it->second;
  }

 private:
  void update_chains(const std::vector<int>& present, int obj, int loc, std::vector<int>& chain) {
    if (!chain.empty()) {
      auto key = chain;
      key.push_back(-1 - obj);
      b_[key] = loc;
    }
    if (int(chain.size()) == max_depth_) return;
    for (int a : present) {
      chain.push_back(a);
      update_chains(present, obj, loc, chain);
      chain.pop_back();
    }
  }
  int max_depth_;
  std::vector<bool> present_;
  std::vector<int> world_;
  std::map<std::vector<int>, int> b_;
};

}  // namespace elmd
