#include "elmd/recall.hpp"

#include <algorithm>
#include <stdexcept>

namespace elmd {

namespace {
struct SplitMix {
  std::uint64_t s;
  explicit SplitMix(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int below(int n) { return int(next() % std::uint64_t(n)); }
};

const std::string& builtin_pool() {
  static const std::string p =
      "the old fox walked along the river and looked at the quiet water while the wind moved the tall grass "
      "a small bird sang on a branch and the children laughed in the garden near the red barn "
      "after lunch the farmer carried a basket of apples to the market and talked with his neighbour about the weather "
      "the cat slept by the warm fire and dreamed of fish and soft milk and long summer days "
      "in the evening the villagers gathered under the big tree to share bread and old stories "
      "a gentle rain fell on the roof and the whole house smelled of wood and wet earth "
      "the boy found a smooth stone by the lake and threw it far across the shining water "
      "they climbed the hill together and watched the sun go down behind the distant mountains ";
  return p;
}
}  // namespace

RecallEpisode make_recall_episode(const RecallConfig& cfg, const std::string& pool_in, int distance, std::uint64_t seed) {
  if (cfg.n_facts < 1 || cfg.key_len < 1 || cfg.digits < 1) throw std::runtime_error("bad RecallConfig");
  SplitMix rng(seed);
  // clean pool view: skip digits and control characters (newline -> space)
  const std::string& pool = pool_in.empty() ? builtin_pool() : pool_in;
  std::vector<std::string> keys;
  std::vector<std::string> vals;
  while (int(keys.size()) < cfg.n_facts) {
    std::string k;
    for (int i = 0; i < cfg.key_len; ++i) k.push_back(char('a' + rng.below(26)));
    if (std::find(keys.begin(), keys.end(), k) != keys.end()) continue;
    std::string v;
    for (int i = 0; i < cfg.digits; ++i) v.push_back(char('0' + rng.below(10)));
    keys.push_back(k);
    vals.push_back(v);
  }
  const int j = rng.below(cfg.n_facts);
  const int fact_len = cfg.key_len + 1 + cfg.digits + 1;
  const int query_len = 1 + cfg.key_len + 1;
  const int after = 1 + (cfg.n_facts - 1 - j) * fact_len;  // trailing space of own fact + the facts after it
  const int filler_len = std::max(0, distance - after - query_len);

  RecallEpisode e;
  e.distance_nominal = distance;
  e.queried = j;
  auto put = [&](const std::string& s) {
    for (unsigned char c : s) {
      e.bytes.push_back(int(c));
      e.answer.push_back(0);
    }
  };
  int own_end = 0;
  for (int i = 0; i < cfg.n_facts; ++i) {
    put(keys[i] + "=" + vals[i]);
    if (i == j) own_end = int(e.bytes.size());
    put(" ");
  }
  // filler: deterministic random offset into the pool, wrapping, dropping digits/control chars
  {
    int need = filler_len;
    std::size_t pos = pool.empty() ? 0 : std::size_t(rng.next() % pool.size());
    std::string f;
    std::size_t guard = 0;
    while (need > 0 && guard++ < pool.size() * 4 + 16) {
      unsigned char c = static_cast<unsigned char>(pool[pos]);
      pos = (pos + 1) % pool.size();
      if (c == '\n' || c == '\r' || c == '\t') c = ' ';
      if ((c >= '0' && c <= '9') || c < 32 || c == 0x7f) continue;
      f.push_back(char(c));
      --need;
    }
    while (need-- > 0) f.push_back(' ');
    put(f);
  }
  put(" " + keys[j] + "=");
  e.answer_start = int(e.bytes.size());
  for (char c : vals[j]) {
    e.bytes.push_back(int(static_cast<unsigned char>(c)));
    e.answer.push_back(1);
  }
  e.distance_actual = e.answer_start - own_end;
  return e;
}

void recall_lm_view(const RecallEpisode& e, std::vector<int>* tokens, std::vector<int>* targets) {
  const std::size_t n = e.bytes.size();
  tokens->assign(e.bytes.begin(), e.bytes.end());
  targets->assign(n, -1);
  for (std::size_t i = 0; i + 1 < n; ++i)
    if (e.answer[i + 1]) (*targets)[i] = e.bytes[i + 1];
}

}  // namespace elmd
