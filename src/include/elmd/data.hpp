// elmd/data.hpp -- TinyStories-valid.txt loader, byte-level tokenizer (token = byte value, 0..255) and
// parallel story streams. Stories are separated in the file by "<|endoftext|>"; inside a stream they are
// joined with the separator byte 0x1E (ASCII record separator), which marks episode boundaries.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "elmd/recall.hpp"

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

// ---- longer real text: public-domain books (PG-19 test split, Rae et al. 2019, arXiv:1911.05507) ----
// Files data/pg19/<id>.txt (see scripts/get_data.*). Carriage returns are removed, separator bytes replaced by spaces.
struct Books {
  std::vector<std::string> train;  // books used as a training source
  std::vector<std::string> eval;   // held-out books (never trained on) for the long-context bpc eval
};
// Files are sorted by name; the books whose file stem is in eval_ids go to `eval`, the rest to `train`.
// Returns empty Books if the directory is missing or has no .txt files.
Books load_books(const std::string& dir, const std::vector<std::string>& eval_ids);
// Non-overlapping slices of `len` bytes from the held-out books (per_book per book, spaced evenly), as token streams.
std::vector<std::vector<int>> book_eval_streams(const Books& b, int len, int per_book);

// Mix of training sources by TOKEN share. share_stories + share_recall + share_books need not sum to 1 (normalised).
struct MixConfig {
  double share_stories = 1.0, share_recall = 0.0, share_books = 0.0;
  int book_doc_len = 4096;  // bytes per book document
  bool stories_only() const { return share_recall <= 0 && share_books <= 0; }
};

// Same interface as StoryStreams. Stream b draws story documents b, b+B, ... in order (so the retention-probe
// stories are the same as with StoryStreams), recall documents (fresh seeds), and book slices, chosen per document with
// probability proportional to share / expected_length. Everything is deterministic given `seed`.
class MixedStreams {
 public:
  MixedStreams(const std::vector<std::string>& stories, const Books& books, const RecallConfig& recall,
               const std::string& recall_pool, const MixConfig& mix, int B, std::uint64_t seed);
  void next(int T, std::vector<int>& tokens, std::vector<int>& targets);
  long long docs_stories() const { return n_story_; }
  long long docs_recall() const { return n_recall_; }
  long long docs_books() const { return n_book_; }
  long long tokens_stories() const { return t_story_; }
  long long tokens_recall() const { return t_recall_; }
  long long tokens_books() const { return t_book_; }

 private:
  void refill(int b, std::size_t need);
  const std::vector<std::string>& s_;
  const Books& books_;
  RecallConfig rc_;
  std::string pool_;
  MixConfig mix_;
  int B_;
  std::uint64_t seed_;
  double p_story_ = 1, p_recall_ = 0, p_book_ = 0;
  std::vector<std::size_t> next_story_;
  std::vector<std::vector<int>> buf_;
  std::vector<std::size_t> pos_;
  std::vector<std::uint64_t> rng_;
  std::uint64_t recall_counter_ = 0;
  long long n_story_ = 0, n_recall_ = 0, n_book_ = 0, t_story_ = 0, t_recall_ = 0, t_book_ = 0;
};

// Concatenate stories (with separators) and cut into B contiguous slices of equal length.
std::vector<std::vector<int>> make_eval_streams(const std::vector<std::string>& stories, int B);

}  // namespace elmd
