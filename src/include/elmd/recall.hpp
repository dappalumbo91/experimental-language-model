// elmd/recall.hpp -- deterministic long-range recall episodes (key=value facts, distractor text, then a query).
//
// Task design: associative recall / multi-query associative recall, as in "Zoology" (Arora et al. 2023,
// arXiv:2312.04927: key-value pairs, then a cloze query "key=" whose answer is the stored value), combined with the
// distance control of passkey retrieval (Mohtashami & Jaggi 2023, "Landmark Attention", arXiv:2305.16300: the fact is hidden in filler text and
// asked about after a controlled amount of distractor text). Needle-in-a-haystack style, but byte-level and
// with several facts so the model has to bind a key to its value, not just remember "the last number".
//
// Episode text (bytes):   "kqzv=4821 mrto=0937 " + filler (distractor text, no digits) + " mrto=" + "0937"
//   * facts: n_facts entries "key=value " (key: key_len lowercase letters, distinct; value: `digits` digits)
//   * one fact is queried (uniformly at random); the query is " key=" and the answer is its value
//   * the DISTANCE is the number of bytes from the end of the queried fact's value to the first answer byte
//   * only the answer bytes are scored (answer-token masking): recall tokens are the digits, nothing else.
// Distances and everything else here are STARTING GUESSES chosen by the code author, not decisions.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace elmd {

struct RecallConfig {
  int n_facts = 2;
  int key_len = 4;
  int digits = 4;
  // nominal distances in bytes (= tokens for the byte tokenizer); 32 is inside the 64-token window
  std::vector<int> distances = {32, 128, 256, 1024, 4096};
};

struct RecallEpisode {
  std::vector<int> bytes;               // the whole text
  std::vector<unsigned char> answer;    // 1 where bytes[i] is an answer byte
  int distance_nominal = 0;             // requested
  int distance_actual = 0;              // measured as defined above (>= nominal unless the minimum is larger)
  int answer_start = 0;                 // index of the first answer byte
  int queried = 0;                      // which of the facts was queried
};

// pool = distractor text source (e.g. held-out stories joined). Empty pool -> a built-in text. Digits and control
// characters are removed from the pool so that the only digits in an episode are fact values and the answer.
RecallEpisode make_recall_episode(const RecallConfig& cfg, const std::string& pool, int distance, std::uint64_t seed);

// Next-byte language-model view of an episode: tokens[i] = bytes[i], targets[i] = bytes[i+1] if bytes[i+1] is an
// answer byte, else -1 (ignored). tokens/targets have length bytes.size(); the last target is always -1.
void recall_lm_view(const RecallEpisode& e, std::vector<int>* tokens, std::vector<int>* targets);

// Number of answer bytes (cfg.digits).
inline int recall_answer_bytes(const RecallConfig& cfg) { return cfg.digits; }

}  // namespace elmd
