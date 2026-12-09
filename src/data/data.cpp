#include "elmd/data.hpp"

#include <algorithm>
#include <filesystem>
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

// ---------------------------------------------------------------------------------------------------------------
// books and mixed streams
// ---------------------------------------------------------------------------------------------------------------
namespace elmd {

Books load_books(const std::string& dir, const std::vector<std::string>& eval_ids) {
  Books out;
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return out;
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(dir, ec))
    if (e.is_regular_file() && e.path().extension() == ".txt") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  for (auto& f : files) {
    std::ifstream in(f, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str(), clean;
    clean.reserve(s.size());
    for (char ch : s) {
      const unsigned char u = static_cast<unsigned char>(ch);
      if (u == '\r') continue;
      clean.push_back(u == kSepToken ? ' ' : ch);
    }
    const std::string stem = f.stem().string();
    const bool ev = std::find(eval_ids.begin(), eval_ids.end(), stem) != eval_ids.end();
    (ev ? out.eval : out.train).push_back(std::move(clean));
  }
  return out;
}

std::vector<std::vector<int>> book_eval_streams(const Books& b, int len, int per_book) {
  std::vector<std::vector<int>> out;
  for (const std::string& s : b.eval) {
    if (int(s.size()) < len) continue;
    const int n = std::min<int>(per_book, int(s.size()) / len);
    // evenly spaced, non-overlapping slice starts
    const std::size_t room = s.size() - std::size_t(len) * n;
    for (int i = 0; i < n; ++i) {
      const std::size_t start = std::size_t(i) * std::size_t(len) + (n > 1 ? room * std::size_t(i) / std::size_t(n - 1) : 0);
      std::vector<int> v;
      v.reserve(std::size_t(len));
      for (int k = 0; k < len; ++k) v.push_back(int(static_cast<unsigned char>(s[start + std::size_t(k)])));
      out.push_back(std::move(v));
    }
  }
  return out;
}

namespace {
inline std::uint64_t mix64(std::uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
}  // namespace

MixedStreams::MixedStreams(const std::vector<std::string>& stories, const Books& books, const RecallConfig& recall,
                           const std::string& recall_pool, const MixConfig& mix, int B, std::uint64_t seed)
    : s_(stories), books_(books), rc_(recall), pool_(recall_pool), mix_(mix), B_(B), seed_(seed), next_story_(B),
      buf_(B), pos_(B, 0), rng_(B) {
  for (int b = 0; b < B; ++b) {
    next_story_[b] = std::size_t(b);
    rng_[b] = mix64(seed * 1000003ull + std::uint64_t(b) + 17);
  }
  double mean_story = 0;
  for (std::size_t i = 0; i < std::min<std::size_t>(stories.size(), 2000); ++i) mean_story += double(stories[i].size() + 1);
  mean_story /= double(std::max<std::size_t>(1, std::min<std::size_t>(stories.size(), 2000)));
  double mean_recall = 0;
  for (int d : recall.distances) mean_recall += double(d + 30);
  mean_recall /= double(std::max<std::size_t>(1, recall.distances.size()));
  const bool have_books = !books.train.empty();
  const double ws = std::max(0.0, mix.share_stories), wr = std::max(0.0, mix.share_recall),
               wb = have_books ? std::max(0.0, mix.share_books) : 0.0;
  const double a = ws / mean_story, c = wr / std::max(1.0, mean_recall), d = wb / double(mix.book_doc_len);
  const double z = a + c + d;
  p_story_ = z > 0 ? a / z : 1.0;
  p_recall_ = z > 0 ? c / z : 0.0;
  p_book_ = z > 0 ? d / z : 0.0;
}

void MixedStreams::refill(int b, std::size_t need) {
  auto& buf = buf_[b];
  if (pos_[b] > 0) {
    buf.erase(buf.begin(), buf.begin() + std::ptrdiff_t(pos_[b]));
    pos_[b] = 0;
  }
  while (buf.size() < need) {
    rng_[b] = mix64(rng_[b]);
    const double u = double(rng_[b] >> 11) / double(1ull << 53);
    std::size_t before = buf.size();
    if (u < p_story_) {
      const std::string& s = s_[next_story_[b] % s_.size()];
      next_story_[b] += std::size_t(B_);
      for (unsigned char ch : s) buf.push_back(int(ch));
      buf.push_back(kSepToken);
      ++n_story_;
      t_story_ += (long long)(buf.size() - before);
    } else if (u < p_story_ + p_recall_) {
      rng_[b] = mix64(rng_[b]);
      const int dist = rc_.distances[std::size_t(rng_[b] % rc_.distances.size())];
      const RecallEpisode e = make_recall_episode(rc_, pool_, dist, mix64(seed_ * 7919ull + rng_[b]));
      for (int x : e.bytes) buf.push_back(x);
      buf.push_back(kSepToken);
      ++n_recall_;
      t_recall_ += (long long)(buf.size() - before);
    } else {
      rng_[b] = mix64(rng_[b]);
      const std::string& bk = books_.train[std::size_t(rng_[b] % books_.train.size())];
      rng_[b] = mix64(rng_[b]);
      const std::size_t len = std::min<std::size_t>(std::size_t(mix_.book_doc_len), bk.size());
      const std::size_t start = bk.size() > len ? std::size_t(rng_[b] % (bk.size() - len)) : 0;
      for (std::size_t k = 0; k < len; ++k) buf.push_back(int(static_cast<unsigned char>(bk[start + k])));
      buf.push_back(kSepToken);
      ++n_book_;
      t_book_ += (long long)(buf.size() - before);
    }
  }
}

void MixedStreams::next(int T, std::vector<int>& tokens, std::vector<int>& targets) {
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

}  // namespace elmd
