#include "elmd/data.hpp"

#include <algorithm>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace elmd {

static std::string trim(const std::string& s) {
  std::size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
  return s.substr(a, b - a);
}

Corpus load_tinystories(const std::string& path, std::uint64_t seed, int n_val, int n_control) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string all = ss.str();
  Corpus c;
  c.file_bytes = all.size();
  const std::string sep = "<|endoftext|>";
  std::vector<std::string> stories;
  std::size_t a = 0;
  while (a < all.size()) {
    std::size_t b = all.find(sep, a);
    if (b == std::string::npos) b = all.size();
    std::string s = trim(all.substr(a, b - a));
    for (auto& ch : s)
      if (static_cast<unsigned char>(ch) == kSepToken) ch = ' ';
    if (!s.empty()) stories.push_back(std::move(s));
    a = b + sep.size();
  }
  c.n_stories = stories.size();
  std::mt19937_64 g(seed);
  std::shuffle(stories.begin(), stories.end(), g);
  if (int(stories.size()) < n_val + n_control + 100) throw std::runtime_error("too few stories");
  c.val.assign(stories.begin(), stories.begin() + n_val);
  c.control.assign(stories.begin() + n_val, stories.begin() + n_val + n_control);
  c.train.assign(stories.begin() + n_val + n_control, stories.end());
  return c;
}

StoryStreams::StoryStreams(const std::vector<std::string>& stories, int B)
    : s_(stories), B_(B), next_story_(B), buf_(B), pos_(B, 0) {
  for (int b = 0; b < B; ++b) next_story_[b] = std::size_t(b);
}

void StoryStreams::refill(int b, std::size_t need) {
  auto& buf = buf_[b];
  if (pos_[b] > 0) {
    buf.erase(buf.begin(), buf.begin() + std::ptrdiff_t(pos_[b]));
    pos_[b] = 0;
  }
  while (buf.size() < need) {
    const std::string& s = s_[next_story_[b] % s_.size()];  // wraps around if the budget exceeds the data
    next_story_[b] += std::size_t(B_);
    ++started_;
    for (unsigned char ch : s) buf.push_back(int(ch));
    buf.push_back(kSepToken);
  }
}

void StoryStreams::next(int T, std::vector<int>& tokens, std::vector<int>& targets) {
  tokens.assign(std::size_t(B_) * T, 0);
  targets.assign(std::size_t(B_) * T, 0);
  for (int b = 0; b < B_; ++b) {
    if (buf_[b].size() < pos_[b] + std::size_t(T) + 1) refill(b, std::size_t(T) + 1);
    for (int t = 0; t < T; ++t) {
      tokens[std::size_t(b) * T + t] = buf_[b][pos_[b] + t];
      targets[std::size_t(b) * T + t] = buf_[b][pos_[b] + t + 1];
    }
    pos_[b] += std::size_t(T);
  }
}

std::vector<std::vector<int>> make_eval_streams(const std::vector<std::string>& stories, int B) {
  std::vector<int> all;
  for (auto& s : stories) {
    for (unsigned char ch : s) all.push_back(int(ch));
    all.push_back(kSepToken);
  }
  const std::size_t L = all.size() / std::size_t(B);
  std::vector<std::vector<int>> out(B);
  for (int b = 0; b < B; ++b) out[b].assign(all.begin() + std::ptrdiff_t(b * L), all.begin() + std::ptrdiff_t((b + 1) * L));
  return out;
}

}  // namespace elmd
