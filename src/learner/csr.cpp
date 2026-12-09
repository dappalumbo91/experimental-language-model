#include "elmd/csr.hpp"

#include <algorithm>
#include <cstring>

namespace elmd {

static void put_u32(std::vector<unsigned char>& b, std::uint32_t v) {
  unsigned char x[4];
  std::memcpy(x, &v, 4);  // little-endian hosts only (checked by is_little_endian in tests)
  b.insert(b.end(), x, x + 4);
}
static void put_str(std::vector<unsigned char>& b, const std::string& s) {
  put_u32(b, std::uint32_t(s.size()));
  b.insert(b.end(), s.begin(), s.end());
}

std::vector<unsigned char> csr_export(const RelGraph& g) {
  std::vector<RelGraph::Edge> e = g.edges;
  std::sort(e.begin(), e.end(), [](const RelGraph::Edge& a, const RelGraph::Edge& b) {
    if (a.src != b.src) return a.src < b.src;
    if (a.rel != b.rel) return a.rel < b.rel;
    return a.dst < b.dst;
  });
  const std::uint32_t N = std::uint32_t(g.node_id.size());
  std::vector<unsigned char> out(kCsrMagic, kCsrMagic + 8);
  put_u32(out, N);
  put_u32(out, std::uint32_t(e.size()));
  put_u32(out, std::uint32_t(g.rel_name.size()));
  for (std::uint32_t i = 0; i < N; ++i) {
    put_str(out, g.node_id[i]);
    put_str(out, i < g.node_kind.size() ? g.node_kind[i] : std::string());
  }
  for (auto& r : g.rel_name) put_str(out, r);
  std::vector<std::uint32_t> row(N + 1, 0);
  for (auto& x : e) row[std::size_t(x.src) + 1]++;
  for (std::uint32_t i = 0; i < N; ++i) row[i + 1] += row[i];
  for (auto v : row) put_u32(out, v);
  for (auto& x : e) put_u32(out, std::uint32_t(x.dst));
  for (auto& x : e) put_u32(out, std::uint32_t(x.rel));
  return out;
}

bool csr_parse(const unsigned char* d, std::size_t n, CsrGraph* g) {
  std::size_t off = 0;
  auto get_u32 = [&](std::uint32_t* v) {
    if (off + 4 > n) return false;
    std::memcpy(v, d + off, 4);
    off += 4;
    return true;
  };
  auto get_str = [&](std::string* s) {
    std::uint32_t len;
    if (!get_u32(&len) || off + len > n) return false;
    s->assign(reinterpret_cast<const char*>(d + off), len);
    off += len;
    return true;
  };
  if (n < 20 || std::memcmp(d, kCsrMagic, 8) != 0) return false;
  off = 8;
  std::uint32_t N, E, R;
  if (!get_u32(&N) || !get_u32(&E) || !get_u32(&R)) return false;
  g->node_id.resize(N);
  g->node_kind.resize(N);
  g->rel_name.resize(R);
  for (std::uint32_t i = 0; i < N; ++i)
    if (!get_str(&g->node_id[i]) || !get_str(&g->node_kind[i])) return false;
  for (std::uint32_t i = 0; i < R; ++i)
    if (!get_str(&g->rel_name[i])) return false;
  g->row_ptr.resize(std::size_t(N) + 1);
  g->col_idx.resize(E);
  g->edge_rel_id.resize(E);
  for (auto& v : g->row_ptr)
    if (!get_u32(&v)) return false;
  for (auto& v : g->col_idx) {
    std::uint32_t u;
    if (!get_u32(&u)) return false;
    v = std::int32_t(u);
  }
  for (auto& v : g->edge_rel_id) {
    std::uint32_t u;
    if (!get_u32(&u)) return false;
    v = std::int32_t(u);
  }
  if (g->row_ptr.back() != E) return false;
  return off == n;
}

CsrGraphView CsrGraph::view() const {
  CsrGraphView v{};
  v.num_nodes = std::uint32_t(node_id.size());
  v.num_edges = std::uint32_t(col_idx.size());
  v.num_rels = std::uint32_t(rel_name.size());
  v.row_ptr = row_ptr.data();
  v.col_idx = col_idx.data();
  v.edge_rel_id = edge_rel_id.data();
  return v;
}

}  // namespace elmd
