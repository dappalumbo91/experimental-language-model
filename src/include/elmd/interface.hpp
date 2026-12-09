// elmd/interface.hpp  --  DRAFT 0.2  (plug between the "core" and the "learner")
//
// STATUS: design sketch. Compiled on the box with g++ 14.2.0 (-std=c++20 -Wall -Wextra) on 2026-12-09 with no
// warnings, and the contract test in src/tests/puppet_contract_test.cpp passed. Struct sizes were also
// cross-checked against an independent ctypes mirror (src/tools/layout_check.py). Not yet compiled with MSVC.
// Compile check: g++ -std=c++20 -fsyntax-only -Wall -Wextra -I src/include -x c++ src/include/elmd/interface.hpp
//
// DECIDED BY DAMIAN ON 2026-12-09 (details in interface_spec.md sections 2.3 and 8):
//   D-S1 surprise  = Bayesian belief shift (KL over hypotheses), counted ONLY if prediction error is also above
//                    its running baseline (an AND gate). Helper: evaluate_surprise().
//   D-S3 clock     = chunk size is adjustable at runtime/config; default kDefaultChunkTokens = 64 tokens.
//   D-S4 reward    = prediction accuracy AND retention of it over time come first; efficiency is secondary.
//                    How they are combined (lexicographic / weighted / constrained) is still OPEN: nothing here
//                    picks one.
//
// WHAT THIS FILE DOES NOT DO: it sets no rules. Every number marked "CANDIDATE" is a starting guess for
// Damian to accept, change or discard. Pass/fail rules, tolerances and scoring are not in this file.
//
// Design rules for the wire structs (the ones sent between the two sides):
//   * plain fixed-width fields, no pointers, no virtuals, no std:: containers
//   * explicit reserved fields instead of hidden padding; sizes pinned with static_assert
//   * little-endian only (x86-64 Windows and Linux); see is_little_endian()
//   * every message starts with ElmdHeader (magic, version, type, size, sequence, clock stamp)
// Variable-length data (tokens, vectors, CSR graphs) follows a fixed header as trailing arrays,
// and the C++ side hands out non-owning "View" structs that point at those arrays.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace elmd {

// ----------------------------------------------------------------------------------------------
// Constants
// ----------------------------------------------------------------------------------------------
constexpr std::uint32_t kMagic = 0x444D4C45u;      // bytes on the wire: 'E' 'L' 'M' 'D'
constexpr std::uint16_t kVersionMajor = 0;         // bump on any layout change
constexpr std::uint16_t kVersionMinor = 3;         // 0.3 (2026-12-09): CoreConfig.batch_streams, ILearner::observe_chunk; 0.2: surprise slots renamed. Wire sizes unchanged. Bump on backward-compatible additions
constexpr std::uint32_t kMaxLayers = 32;           // CAPACITY, not a model decision: covers the 24-32 layer
                                                   // examples in compute_bloat.pdf
constexpr std::uint32_t kAutoSlot = 0xFFFFFFFFu;   // "core chooses the anchor slot"
constexpr std::uint32_t kAllLayers = 0xFFFFFFFFu;  // "every layer"
constexpr unsigned char kCsrMagic[8] = {'C', 'S', 'R', 'G', '0', '0', '0', '1'};  // Track 2 CSR binary magic

// DECIDED 2026-12-09 (D-S3): chunk size is adjustable at runtime / in config; this is only the starting value.
constexpr std::uint32_t kDefaultChunkTokens = 64;

// ----------------------------------------------------------------------------------------------
// Enums (API-level; the wire fields that carry them are plain fixed-width integers)
// ----------------------------------------------------------------------------------------------
enum class Status : std::uint32_t {
  Ok = 0,
  BadMagic,
  BadVersion,
  BadSize,
  OutOfRange,
  NonFinite,
  ClockViolation,
  Unsupported,
  CapacityExceeded,
  NotFound,
  InternalError
};

enum class MsgType : std::uint16_t {
  Report = 1,          // core -> learner, per chunk
  Knob = 2,            // learner -> core, per chunk
  EpisodeRecord = 3,   // core -> learner, per episode
  AnchorSnapshot = 4,  // core -> learner (inspection / cold archive)
  AnchorWrite = 5,     // learner -> core
  SchemaRecord = 6,    // learner -> core (read-only for the core)
  ScheduleBatch = 7,   // learner -> core training loop
  PracticeResult = 8   // core -> learner
};

// OFF is the baseline: knobs are ignored (neutral values used), anchor writes and practice schedules from the
// learner are ignored, the core behaves as if the learner did not exist. Reports are still produced.
enum class PlugMode : std::uint32_t { Off = 0, OpenLoop = 1, ClosedLoop = 2 };

enum class Phase : std::uint32_t { Online = 0, Consolidation = 1, Eval = 2 };  // Eval: no learning, no writes
enum class LayerMode : std::uint32_t { GlobalOnly = 0, PerLayer = 1 };         // GlobalOnly: layer[0] applies to all
enum class RangePolicy : std::uint32_t { Reject = 0, Clamp = 1 };
enum class DType : std::uint32_t { F32 = 0, F16 = 1, BF16 = 2 };
enum class ScheduleKind : std::uint32_t { Replay = 0, Practice = 1, Probe = 2 };
enum class AnchorPayload : std::uint32_t { TokenIds = 0, KvVectors = 1, SchemaLookup = 2 };

// Bit flags
constexpr std::uint32_t kKnobFlagHold = 1u << 0;            // learner asks core to keep the previous knobs
constexpr std::uint32_t kStatusKnobsRejected = 1u << 0;     // ReportFrame.status_flags
constexpr std::uint32_t kStatusNonFinite = 1u << 1;
constexpr std::uint32_t kStatusAnchorFull = 1u << 2;
constexpr std::uint32_t kStatusBaselineMode = 1u << 3;

// Bit flags in KnobFrame.surprise_flags (D-S1 AND gate, DECIDED 2026-12-09)
constexpr std::uint32_t kSurpriseGatePassed = 1u << 0;    // gated surprise is active this chunk
constexpr std::uint32_t kSurpriseBeliefValid = 1u << 1;  // belief_shift_kl was computed
constexpr std::uint32_t kSurpriseErrorValid = 1u << 2;   // the error check (error_excess_z) was available

// ----------------------------------------------------------------------------------------------
// Clock and message header  (see interface_spec.md section 4)
// ----------------------------------------------------------------------------------------------
struct ClockStamp {
  std::uint64_t token_tick;    // count of tokens the core has processed (monotonic)
  std::uint32_t chunk_tick;    // count of chunks (monotonic)
  std::uint32_t episode_tick;  // count of episodes begun (monotonic)
  std::uint32_t phase;         // Phase
  std::uint32_t reserved0;
};

struct ElmdHeader {
  std::uint32_t magic;          // kMagic
  std::uint16_t version_major;
  std::uint16_t version_minor;
  std::uint16_t msg_type;       // MsgType
  std::uint16_t flags;          // reserved, 0
  std::uint32_t payload_bytes;  // bytes after this header, including trailing arrays
  std::uint32_t seq;            // per-sender, per-type sequence number, +1 per message
  std::uint32_t reserved0;
  ClockStamp stamp;             // sender's clock when the message was made
};

// ----------------------------------------------------------------------------------------------
// Knob bus, core -> learner:  ReportFrame (one per chunk)
// ----------------------------------------------------------------------------------------------
struct LayerReport {
  float latch_sat_frac;    // fraction of latch units sitting near +/-1 (how "locked" the latches are)
  float latch_flip_rate;   // flips per latch unit during the chunk
  float refrac_mean;       // mean refractory level
  float gate_fire_frac;    // fraction of (token, unit) salience gates that fired
  float anchor_fill_frac;  // filled anchor slots / capacity
  float clamp_frac;        // fraction of updates that hit a clamp (stability telemetry)
  float grad_norm;         // 0 if not training this chunk
  std::uint32_t anchor_writes;     // anchor slots written during the chunk
  std::uint32_t anchor_evictions;  // anchor slots evicted during the chunk
  std::uint32_t reserved0;
};

struct ReportFrame {
  ElmdHeader header;
  std::uint64_t peak_state_bytes;
  std::uint32_t n_layers;                  // number of valid entries in layer[]
  std::uint32_t n_tokens;                  // tokens processed in this chunk
  std::uint32_t status_flags;              // kStatus*
  std::uint32_t anchor_requests_applied;   // acks for AnchorWrite requests received since last report
  std::uint32_t anchor_requests_rejected;
  std::uint32_t nan_inf_count;             // NaN/Inf events seen in core state this chunk
  std::uint32_t step_time_us;              // wall time for the chunk (telemetry only)
  std::uint32_t error_check_valid;          // 1 if error_excess_z / the baseline are meaningful (0 = not computed yet, e.g. first chunks)
  float nll_mean;                          // mean next-token negative log-likelihood over the chunk (nats): prediction error
  float nll_max;
  float nll_baseline_ema;                  // core's running baseline of nll_mean (the "usual" level the error check compares against)
  float error_excess_z;                    // (nll_mean - baseline) / running spread: the ERROR CHECK half of the AND gate (D-S1).
                                           //   This is NOT the surprise itself. Was named surprise_nll_z in draft 0.1.
  float reserved1;                         // was surprise_grad (Titans-style candidate, dropped as a surprise definition on 2026-12-09)
  float reserved0;
  LayerReport layer[kMaxLayers];
};

// ----------------------------------------------------------------------------------------------
// Knob bus, learner -> core:  KnobFrame (one per chunk, applied at the START of a chunk)
// "Neutral" values are chosen so that neutral == no effect (multipliers 1, offsets 0).
// ----------------------------------------------------------------------------------------------
struct LayerKnobs {
  float latch_write_thr_offset;  // ADDED to the latch/salience write threshold   (neutral 0)
  float anchor_salience_boost;   // ADDED to the anchor salience score            (neutral 0)
  float refractory_scale;        // MULTIPLIES refractory gain/decay              (neutral 1)
  float decay_timescale_scale;   // MULTIPLIES the oscillator/latch time constant (neutral 1)
};

struct KnobFrame {
  ElmdHeader header;
  std::uint32_t mode;             // PlugMode
  std::uint32_t layer_mode;       // LayerMode
  std::uint32_t effective_chunk;  // chunk_tick at which these knobs start to apply
  std::uint32_t write_enable;     // 0 freezes all memory writes (latch flips from salience, anchor writes)
  std::uint32_t learn_enable;     // 0 freezes weight/fast-weight learning
  std::uint32_t flags;            // kKnobFlag*
  std::uint32_t reserved0;
  std::uint32_t reserved1;
  float lr_gain;                  // MULTIPLIES the base learning rate                       (neutral 1)
  float third_factor;             // signed "stamp-in" broadcast, dopamine-like               (neutral 0)
  float exploration_temp;         // output / stochastic-gate temperature                     (neutral 1)
  float unc_expected;             // learner's "usually noisy" estimate   (informational)
  float unc_unexpected;           // learner's "something changed" estimate (informational)
  float belief_shift_kl;          // learner's Bayesian belief shift (KL over hypotheses): the SURPRISE signal (D-S1)
  float surprise_gated;           // belief_shift_kl if the error check passed, else 0 (AND gate, D-S1). Was reserved2.
  std::uint32_t surprise_flags;   // kSurprise*: whether the gate passed and whether its inputs were valid. Was reserved3.
  LayerKnobs layer[kMaxLayers];
};

// ----------------------------------------------------------------------------------------------
// Memory / data plane records
// ----------------------------------------------------------------------------------------------
// Episode record. Owner of the STORE: learner. Producer: core (one per episode).
// Trailing payload: std::int32_t tokens[n_tokens]; then state_summary[state_summary_dim] of state_summary_dtype.
struct EpisodeRecordHeader {
  std::uint64_t episode_id;
  std::uint64_t start_token_tick;
  std::uint32_t n_tokens;
  std::uint32_t state_summary_dim;    // 0 = none
  std::uint32_t state_summary_dtype;  // DType
  std::uint32_t domain_id;            // e.g. 0 = text, 1 = ConceptARC-like, 2 = OpenToM-like (vocabulary is Damian's)
  std::uint32_t concept_tag_id;
  std::uint32_t flags;
  float nll_mean;
  float nll_max;
  float error_excess_z;               // error-check value (was named surprise_nll_z in draft 0.1); not the surprise itself
  float reserved0;
};

// Anchor snapshot (copy of the live anchor bank, for inspection or cold archive). Owner of the LIVE bank: core.
// Trailing payload (in order): K[n_heads][n_slots][head_dim], V[n_heads][n_slots][head_dim] (dtype),
//                              float salience[n_slots], std::uint32_t age_chunks[n_slots]
struct AnchorSnapshotHeader {
  std::uint64_t snapshot_id;
  std::uint64_t write_tick;
  std::uint32_t layer;
  std::uint32_t n_heads;
  std::uint32_t n_slots;
  std::uint32_t head_dim;
  std::uint32_t dtype;     // DType
  std::uint32_t n_valid;
  std::uint32_t flags;
  std::uint32_t reserved0;
};

// Learner asks the core to write something into the anchor bank. The core may refuse (counted in ReportFrame).
struct AnchorWriteRequest {
  std::uint64_t request_id;
  std::uint64_t schema_id;     // 0 = none
  std::uint32_t layer;         // layer index or kAllLayers
  std::uint32_t slot;          // slot index or kAutoSlot
  std::uint32_t payload_kind;  // AnchorPayload
  std::uint32_t n_payload;     // tokens or floats, depending on payload_kind
  float priority;              // learner's priority; how the core uses it is an open decision
  std::uint32_t reserved0;
};

// CSR graph, binary form, identical to Track 2 "CSRG0001" (csr_export.py, "<8sIII" = 20 bytes).
// Blob layout: header(20) | for each node: str(id), str(kind) | for each rel: str(name) |
//              row_ptr u32[N+1] | col_idx i32[E] | edge_rel_id i32[E]      (str = u32 length + UTF-8 bytes)
// NOTE the string tables make the arrays land at arbitrary byte offsets: parse with memcpy, never by casting.
struct CsrGraphHeader {
  unsigned char magic[8];  // kCsrMagic
  std::uint32_t num_nodes;
  std::uint32_t num_edges;
  std::uint32_t num_rels;
};

// Schema record. Owner: learner (read-only for the core). Written at consolidation, read at retrieval.
// Trailing payload: CSRG0001 blob (csr_blob_bytes) | padding to 8 | PrecondRecord[n_preconds] | TransformOpRecord[n_transform_ops]
struct SchemaRecordHeader {
  std::uint64_t schema_id;
  std::uint64_t created_tick;
  std::uint64_t last_review_tick;
  std::uint32_t n_vars;
  std::uint32_t n_preconds;
  std::uint32_t n_transform_ops;
  std::uint32_t csr_blob_bytes;
  std::uint32_t support;
  std::uint32_t failures;
  float stability_S;     // Track 2 "S": half-life-like stability
  float difficulty_D;    // Track 2 "D"
  std::uint32_t domain_mask;
  std::uint32_t flags;
};
struct PrecondRecord {
  std::uint32_t code;     // predicate vocabulary is the learner's (open decision)
  std::int32_t args[3];   // node / attribute / value ids, -1 = unused
};
struct TransformOpRecord {
  std::uint32_t code;     // e.g. set_color, move_to, place_above, fill_bbox in the Track 2 paper
  std::int32_t args[3];
};

// Replay / practice-schedule queue. Owner of the QUEUE: learner. Consumer: core's training loop.
struct ScheduleItem {
  std::uint64_t item_id;
  std::uint64_t episode_id;   // what to train on (tokens come from IEpisodeStore)
  std::uint64_t schema_id;    // 0 = none
  std::uint64_t due_tick;     // when the learner wanted it (token_tick units)
  std::uint32_t kind;         // ScheduleKind
  std::uint32_t category_id;  // for interleaving
  float priority;
  std::uint32_t flags;
};
struct PracticeBatchHeader {
  std::uint64_t batch_id;
  std::uint64_t created_tick;
  std::uint32_t n_items;      // ScheduleItem[n_items] follows
  std::uint32_t phase;        // Phase
  std::uint32_t reserved0;
  std::uint32_t reserved1;
};
struct PracticeResult {
  std::uint64_t item_id;
  float loss;
  float error;
  float recall_fraction;      // how the core scored its own recall attempt; the grade mapping is the learner's job
  std::uint32_t n_tokens;
  std::uint32_t flags;
  std::uint32_t reserved0;
};

// ----------------------------------------------------------------------------------------------
// Layout pins. These numbers were cross-checked with src/tools/layout_check.py (ctypes mirror).
// ----------------------------------------------------------------------------------------------
template <typename T>
constexpr bool is_wire_pod() {
  return std::is_standard_layout<T>::value && std::is_trivially_copyable<T>::value;
}
static_assert(is_wire_pod<ClockStamp>() && sizeof(ClockStamp) == 24, "ClockStamp layout");
static_assert(is_wire_pod<ElmdHeader>() && sizeof(ElmdHeader) == 48, "ElmdHeader layout");
static_assert(offsetof(ElmdHeader, stamp) == 24, "ElmdHeader.stamp offset");
static_assert(is_wire_pod<LayerReport>() && sizeof(LayerReport) == 40, "LayerReport layout");
static_assert(is_wire_pod<ReportFrame>() && sizeof(ReportFrame) == 1392, "ReportFrame layout");
static_assert(offsetof(ReportFrame, layer) == 112, "ReportFrame.layer offset");
static_assert(is_wire_pod<LayerKnobs>() && sizeof(LayerKnobs) == 16, "LayerKnobs layout");
static_assert(is_wire_pod<KnobFrame>() && sizeof(KnobFrame) == 624, "KnobFrame layout");
static_assert(offsetof(KnobFrame, layer) == 112, "KnobFrame.layer offset");
static_assert(is_wire_pod<EpisodeRecordHeader>() && sizeof(EpisodeRecordHeader) == 56, "EpisodeRecordHeader layout");
static_assert(is_wire_pod<AnchorSnapshotHeader>() && sizeof(AnchorSnapshotHeader) == 48, "AnchorSnapshotHeader layout");
static_assert(is_wire_pod<AnchorWriteRequest>() && sizeof(AnchorWriteRequest) == 40, "AnchorWriteRequest layout");
static_assert(is_wire_pod<CsrGraphHeader>() && sizeof(CsrGraphHeader) == 20, "CSRG0001 header is 20 bytes");
static_assert(is_wire_pod<SchemaRecordHeader>() && sizeof(SchemaRecordHeader) == 64, "SchemaRecordHeader layout");
static_assert(is_wire_pod<PrecondRecord>() && sizeof(PrecondRecord) == 16, "PrecondRecord layout");
static_assert(is_wire_pod<TransformOpRecord>() && sizeof(TransformOpRecord) == 16, "TransformOpRecord layout");
static_assert(is_wire_pod<ScheduleItem>() && sizeof(ScheduleItem) == 48, "ScheduleItem layout");
static_assert(is_wire_pod<PracticeBatchHeader>() && sizeof(PracticeBatchHeader) == 32, "PracticeBatchHeader layout");
static_assert(is_wire_pod<PracticeResult>() && sizeof(PracticeResult) == 32, "PracticeResult layout");

// ----------------------------------------------------------------------------------------------
// Non-owning views (C++ side only; these hold pointers and are NOT wire structs)
// ----------------------------------------------------------------------------------------------
struct EpisodeRecordView {
  const EpisodeRecordHeader* header;
  const std::int32_t* tokens;      // header->n_tokens entries
  const void* state_summary;       // header->state_summary_dim entries of header->state_summary_dtype, or null
};
struct AnchorSnapshotView {
  const AnchorSnapshotHeader* header;
  const void* k;                   // [n_heads][n_slots][head_dim]
  const void* v;
  const float* salience;           // [n_slots]
  const std::uint32_t* age_chunks; // [n_slots]
};
struct SchemaRecordView {
  const SchemaRecordHeader* header;
  const unsigned char* csr_blob;   // header->csr_blob_bytes bytes, CSRG0001
  const PrecondRecord* preconds;
  const TransformOpRecord* ops;
};
struct PracticeBatchView {
  const PracticeBatchHeader* header;
  const ScheduleItem* items;       // header->n_items entries
};
// Mirrors the Zig "CsrViewC" of the Track 2 paper: three flat arrays, no ownership.
struct CsrGraphView {
  std::uint32_t num_nodes;
  std::uint32_t num_edges;
  std::uint32_t num_rels;
  std::uint32_t reserved0;
  const std::uint32_t* row_ptr;      // num_nodes + 1
  const std::int32_t* col_idx;       // num_edges
  const std::int32_t* edge_rel_id;   // num_edges
};

inline bool csr_has_edge(const CsrGraphView& v, std::uint32_t src, std::int32_t rel, std::int32_t dst) noexcept {
  if (src >= v.num_nodes) return false;
  const std::uint32_t start = v.row_ptr[src];
  const std::uint32_t end = v.row_ptr[src + 1];
  if (start > end || end > v.num_edges) return false;
  for (std::uint32_t p = start; p < end; ++p) {
    if (v.col_idx[p] == dst && v.edge_rel_id[p] == rel) return true;
  }
  return false;
}

struct AnchorWriteItem {            // request + the data it refers to
  AnchorWriteRequest req;
  const std::int32_t* token_ids;    // used when req.payload_kind == TokenIds
  const void* vectors;              // used when req.payload_kind == KvVectors
};

struct TokenChunk {
  ClockStamp stamp;                 // stamp.chunk_tick is the chunk being processed
  const std::int32_t* tokens;
  const std::int32_t* targets;      // next-token targets; null at inference
  std::uint32_t n_tokens;
  std::uint32_t reserved0;
};

struct CoreConfig {
  std::uint64_t seed;
  std::uint32_t n_layers;           // must be <= kMaxLayers
  std::uint32_t chunk_tokens;       // chunk size in tokens; adjustable (DECIDED 2026-12-09, D-S3). 0 = use kDefaultChunkTokens (64)
  std::uint32_t mode;               // PlugMode
  std::uint32_t batch_streams;      // parallel token streams per chunk (0 or 1 = single stream). Was reserved0 in 0.2.
};
struct LearnerConfig {
  std::uint64_t seed;
  std::uint32_t n_layers;
  std::uint32_t mode;               // PlugMode
  std::uint32_t max_episodes;       // store capacities: caller's choice (open decision)
  std::uint32_t max_schemas;
  std::uint32_t max_schedule_items;
  std::uint32_t reserved0;
};

// ----------------------------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------------------------
inline bool is_finite(float x) noexcept { return x == x && x >= -3.4028234e38f && x <= 3.4028234e38f; }

inline bool is_little_endian() noexcept {
  const std::uint32_t one = 1u;
  unsigned char first = 0;
  std::memcpy(&first, &one, 1);
  return first == 1;
}

inline ElmdHeader make_header(MsgType type, std::uint32_t payload_bytes, std::uint32_t seq,
                              const ClockStamp& stamp) noexcept {
  ElmdHeader h{};
  h.magic = kMagic;
  h.version_major = kVersionMajor;
  h.version_minor = kVersionMinor;
  h.msg_type = static_cast<std::uint16_t>(type);
  h.payload_bytes = payload_bytes;
  h.seq = seq;
  h.stamp = stamp;
  return h;
}

// Checks magic, major version, message type and that payload_bytes matches what the receiver expects.
// Minor versions are allowed to differ (a newer sender may add trailing fields; older receivers ignore them).
inline Status check_header(const ElmdHeader& h, MsgType expected, std::uint32_t expected_payload_bytes) noexcept {
  if (h.magic != kMagic) return Status::BadMagic;
  if (h.version_major != kVersionMajor) return Status::BadVersion;
  if (h.msg_type != static_cast<std::uint16_t>(expected)) return Status::Unsupported;
  if (h.payload_bytes != expected_payload_bytes) return Status::BadSize;
  return Status::Ok;
}

// A KnobFrame with no effect on the core. Used in PlugMode::Off and as the "puppet" starting point.
inline KnobFrame neutral_knobs(const ClockStamp& now, std::uint32_t seq = 0) noexcept {
  KnobFrame k{};
  k.header = make_header(MsgType::Knob, static_cast<std::uint32_t>(sizeof(KnobFrame) - sizeof(ElmdHeader)), seq, now);
  k.mode = static_cast<std::uint32_t>(PlugMode::Off);
  k.layer_mode = static_cast<std::uint32_t>(LayerMode::GlobalOnly);
  k.effective_chunk = now.chunk_tick;
  k.write_enable = 1;
  k.learn_enable = 1;
  k.lr_gain = 1.0f;
  k.third_factor = 0.0f;
  k.exploration_temp = 1.0f;
  for (std::uint32_t i = 0; i < kMaxLayers; ++i) {
    k.layer[i].latch_write_thr_offset = 0.0f;
    k.layer[i].anchor_salience_boost = 0.0f;
    k.layer[i].refractory_scale = 1.0f;
    k.layer[i].decay_timescale_scale = 1.0f;
  }
  return k;
}

// ----------------------------------------------------------------------------------------------
// Surprise: DECIDED by Damian 2026-12-09 (D-S1).
//   surprise = Bayesian belief shift (KL over hypotheses), counted ONLY if prediction error is also above its
//   running baseline. That AND gate is the noise guard.
// OPEN (not decided): how much "above baseline" is enough (margin / threshold), and how the running baseline is
//   formed (window length, smoothing). So no threshold is written into this file: the caller supplies
//   error_check_passed (is the chunk's error above its baseline, by whatever rule Damian later picks) and the
//   valid flags. If an input is missing or not finite, the result is "not counted" and marked invalid.
// ----------------------------------------------------------------------------------------------
struct SurpriseEval {
  float belief_shift_kl;  // input, unchanged copy
  float gated;            // belief_shift_kl if counted, else 0
  std::uint32_t flags;    // kSurprise*
};

inline SurpriseEval evaluate_surprise(float belief_shift_kl, bool belief_valid, bool error_check_valid,
                                      bool error_check_passed) noexcept {
  SurpriseEval r{};
  r.belief_shift_kl = belief_shift_kl;
  if (belief_valid && is_finite(belief_shift_kl)) r.flags |= kSurpriseBeliefValid;
  if (error_check_valid) r.flags |= kSurpriseErrorValid;
  const bool counted = (r.flags & kSurpriseBeliefValid) != 0 && error_check_valid && error_check_passed;
  if (counted) {
    r.gated = belief_shift_kl;
    r.flags |= kSurpriseGatePassed;
  }
  return r;
}

// Fills the three surprise fields of a KnobFrame from an evaluation (logging/telemetry copy; the core may ignore them).
inline void set_surprise(KnobFrame& k, const SurpriseEval& e) noexcept {
  k.belief_shift_kl = e.belief_shift_kl;
  k.surprise_gated = e.gated;
  k.surprise_flags = e.flags;
}

// Chunk size: DECIDED 2026-12-09 (D-S3) adjustable at runtime/config, default 64 tokens. 0 means "use default".
inline std::uint32_t effective_chunk_tokens(std::uint32_t configured) noexcept {
  return configured == 0 ? kDefaultChunkTokens : configured;
}

// ---- Ranges: OPTIONS, not decisions ---------------------------------------------------------------
struct Range { float lo; float hi; };
struct RangeSpec {
  Range lr_gain;
  Range third_factor;
  Range exploration_temp;
  Range unc;                         // used for unc_expected and unc_unexpected
  Range latch_write_thr_offset;
  Range anchor_salience_boost;
  Range refractory_scale;
  Range decay_timescale_scale;
};

// CANDIDATE ranges: starting guesses with NO published source. They exist so the contract tests have
// something to run against. Damian owns the real ones (spec section 8, decision D-S2).
inline RangeSpec candidate_ranges() noexcept {
  RangeSpec r{};
  r.lr_gain = {0.0f, 4.0f};
  r.third_factor = {-1.0f, 1.0f};
  r.exploration_temp = {0.25f, 2.0f};
  r.unc = {0.0f, 1.0f};
  r.latch_write_thr_offset = {-0.5f, 0.5f};
  r.anchor_salience_boost = {0.0f, 1.0f};
  r.refractory_scale = {0.25f, 4.0f};
  r.decay_timescale_scale = {0.25f, 4.0f};
  return r;
}

namespace detail {
// Returns true if v is acceptable (possibly after clamping). Sets *violated when v was non-finite or out of range.
inline bool check_one(float& v, const Range& r, RangePolicy policy, bool* violated) noexcept {
  if (!is_finite(v)) { *violated = true; return false; }   // non-finite is never clamped
  if (v < r.lo || v > r.hi) {
    *violated = true;
    if (policy == RangePolicy::Reject) return false;
    v = (v < r.lo) ? r.lo : r.hi;
  }
  return true;
}
}  // namespace detail

// Validates (and under RangePolicy::Clamp, repairs) a KnobFrame in place. Only the first n_layers entries of
// layer[] are examined. Returns Ok, OutOfRange or NonFinite. *violated_count (optional) counts offending fields.
inline Status validate_knobs(KnobFrame& k, const RangeSpec& spec, RangePolicy policy, std::uint32_t n_layers,
                             std::uint32_t* violated_count = nullptr) noexcept {
  std::uint32_t bad = 0;
  bool nonfinite = false;
  bool rejected = false;
  auto one = [&](float& v, const Range& r) {
    bool violated = false;
    const bool ok = detail::check_one(v, r, policy, &violated);
    if (violated) ++bad;
    if (!ok) { rejected = true; if (!is_finite(v)) nonfinite = true; }
  };
  one(k.lr_gain, spec.lr_gain);
  one(k.third_factor, spec.third_factor);
  one(k.exploration_temp, spec.exploration_temp);
  one(k.unc_expected, spec.unc);
  one(k.unc_unexpected, spec.unc);
  if (n_layers > kMaxLayers) n_layers = kMaxLayers;
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    one(k.layer[i].latch_write_thr_offset, spec.latch_write_thr_offset);
    one(k.layer[i].anchor_salience_boost, spec.anchor_salience_boost);
    one(k.layer[i].refractory_scale, spec.refractory_scale);
    one(k.layer[i].decay_timescale_scale, spec.decay_timescale_scale);
  }
  if (violated_count) *violated_count = bad;
  if (nonfinite) return Status::NonFinite;
  return rejected ? Status::OutOfRange : Status::Ok;
}

// ----------------------------------------------------------------------------------------------
// Abstract interfaces
// ----------------------------------------------------------------------------------------------
// Supplies episode contents by id. The learner owns the episodic store, so the learner implements this;
// the core's training loop calls it while consuming a PracticeBatch.
class IEpisodeStore {
 public:
  virtual ~IEpisodeStore() = default;
  virtual Status get_episode(std::uint64_t episode_id, EpisodeRecordView* out) = 0;
};

// The main brain (Track 1). Per-token work happens inside process_chunk(). Pointers returned in views stay
// valid only until the next call on the same object.
class ICore {
 public:
  virtual ~ICore() = default;
  ICore() = default;
  ICore(const ICore&) = delete;
  ICore& operator=(const ICore&) = delete;

  virtual std::uint32_t interface_version() const noexcept = 0;   // (major << 16) | minor
  virtual Status configure(const CoreConfig& cfg) = 0;
  virtual Status set_mode(PlugMode mode) = 0;                     // Off = baseline
  virtual Status set_chunk_tokens(std::uint32_t n) = 0;           // runtime chunk-size change (DECIDED adjustable, D-S3); 0 = kDefaultChunkTokens
  virtual Status begin_episode(std::uint64_t episode_id, const ClockStamp& now) = 0;
  virtual Status apply_knobs(const KnobFrame& knobs) = 0;         // takes effect at the next chunk boundary
  virtual Status process_chunk(const TokenChunk& chunk, ReportFrame* report) = 0;
  virtual Status end_episode(EpisodeRecordView* record) = 0;
  virtual Status snapshot_anchors(std::uint32_t layer, AnchorSnapshotView* out) = 0;
  virtual Status submit_anchor_write(const AnchorWriteItem& item) = 0;
  virtual Status train_on(const PracticeBatchView& batch, IEpisodeStore& store, PracticeResult* results_out,
                          std::uint32_t results_capacity, std::uint32_t* n_results) = 0;
  virtual Status reset() = 0;
};

// The learning side (Track 2).
class ILearner : public IEpisodeStore {
 public:
  ~ILearner() override = default;
  ILearner() = default;
  ILearner(const ILearner&) = delete;
  ILearner& operator=(const ILearner&) = delete;

  virtual std::uint32_t interface_version() const noexcept = 0;
  virtual Status configure(const LearnerConfig& cfg) = 0;
  virtual Status set_mode(PlugMode mode) = 0;
  virtual Status observe_report(const ReportFrame& report) = 0;
  // Added in 0.3: the learner sees the same input chunk the core saw (needed for the Bayesian belief shift, D-S1).
  // Called by drive_chunk() right after process_chunk() and before observe_report(). Default: ignore.
  virtual Status observe_chunk(const TokenChunk& chunk) { (void)chunk; return Status::Ok; }
  virtual Status observe_episode(const EpisodeRecordView& record) = 0;           // learner copies what it keeps
  virtual Status compute_knobs(const ClockStamp& now, KnobFrame* out) = 0;
  virtual Status collect_anchor_writes(AnchorWriteItem* out, std::uint32_t capacity, std::uint32_t* n_out) = 0;
  virtual Status next_practice_batch(const ClockStamp& now, std::uint32_t max_items, ScheduleItem* items_out,
                                     PracticeBatchHeader* header_out) = 0;
  virtual Status observe_practice_results(const PracticeResult* results, std::uint32_t n) = 0;
  virtual Status consolidate(const ClockStamp& now) = 0;                         // offline phase hook
  virtual Status get_schema(std::uint64_t schema_id, SchemaRecordView* out) = 0;
  virtual Status reset() = 0;
};

constexpr std::uint32_t interface_version() noexcept {
  return (static_cast<std::uint32_t>(kVersionMajor) << 16) | static_cast<std::uint32_t>(kVersionMinor);
}

// ----------------------------------------------------------------------------------------------
// Reference driver: the ORDER of calls for one chunk. Both sides can test against this.
//   1. learner computes knobs from reports up to the previous chunk  (inherent lag: one chunk)
//   2. knobs are validated under the caller's range policy
//   3. core applies knobs, processes the chunk, returns a report
//   4. learner observes the report; in ClosedLoop, queued anchor writes are delivered to the core
// In PlugMode::Off the learner's outputs are not used at all (neutral knobs, no anchor writes).
// ----------------------------------------------------------------------------------------------
#define ELMD_TRY(expr)                                     \
  do {                                                     \
    const ::elmd::Status elmd_s_ = (expr);                 \
    if (elmd_s_ != ::elmd::Status::Ok) return elmd_s_;     \
  } while (0)

inline Status drive_chunk(ICore& core, ILearner& learner, PlugMode mode, const TokenChunk& chunk,
                          const RangeSpec& ranges, RangePolicy policy, std::uint32_t n_layers, std::uint32_t seq,
                          ReportFrame* report_out, KnobFrame* knobs_out) {
  KnobFrame knobs = neutral_knobs(chunk.stamp, seq);
  if (mode != PlugMode::Off) {
    ELMD_TRY(learner.compute_knobs(chunk.stamp, &knobs));
    if (knobs.effective_chunk < chunk.stamp.chunk_tick) return Status::ClockViolation;  // stale knobs
    ELMD_TRY(validate_knobs(knobs, ranges, policy, n_layers));
  }
  knobs.mode = static_cast<std::uint32_t>(mode);
  ELMD_TRY(core.apply_knobs(knobs));
  if (knobs_out) *knobs_out = knobs;
  ELMD_TRY(core.process_chunk(chunk, report_out));
  ELMD_TRY(learner.observe_chunk(chunk));
  ELMD_TRY(learner.observe_report(*report_out));
  if (mode == PlugMode::ClosedLoop) {
    AnchorWriteItem items[8];
    std::uint32_t n = 0;
    ELMD_TRY(learner.collect_anchor_writes(items, 8, &n));
    for (std::uint32_t i = 0; i < n && i < 8; ++i) ELMD_TRY(core.submit_anchor_write(items[i]));
  }
  return Status::Ok;
}
#undef ELMD_TRY

}  // namespace elmd
