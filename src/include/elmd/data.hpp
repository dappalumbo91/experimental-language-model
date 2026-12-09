// elmd/data.hpp -- TinyStories-valid.txt loader, byte-level tokenizer (token = byte value, 0..255) and
// parallel story streams. Stories are separated in the file by "<|endoftext|>"; inside a stream they are
// joined with the separator byte 0x1E (ASCII record separator), which marks episode boundaries.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace elmd {

constexpr int kSepToken = 0x1E;

struct Corpus {
  std::vector<std::string> train;     // training stories (shuffled with a fixed seed)
  std::vector<std::string> val;       // held-out stories for validation bits-per-byte
  std::vector<std::string> control;   // held-out stories used as the retention-probe control set
  std::size_t file_bytes = 0, n_stories = 0;
};

// Throws std::runtime_error if the file cannot be read.
Corpus load_tinystories(const std::string& path, std::uint64_t seed, int n_val, int n_control);

class StoryStreams {
 public:
  // stream b receives stories train[b], train[b+B], train[b+2B], ...
  StoryStreams(const std::vector<std::string>& stories, int B);
  // Fills tokens/targets [B][T] with the next T bytes of each stream (targets = following byte).
  void next(int T, std::vector<int>& tokens, std::vector<int>& targets);
  long long stories_started() const { return started_; }

 private:
  void refill(int b, std::size_t need);
  const std::vector<std::string>& s_;
  int B_;
  std::vector<std::size_t> next_story_;
  std::vector<std::vector<int>> buf_;
  std::vector<std::size_t> pos_;
  long long started_ = 0;
};

// Concatenate stories (with separators) and cut into B contiguous slices of equal length.
std::vector<std::vector<int>> make_eval_streams(const std::vector<std::string>& stories, int B);

}  // namespace elmd
