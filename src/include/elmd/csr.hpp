// elmd/csr.hpp -- relational graphs in the Track 2 "CSRG0001" binary form (science_of_learning.pdf csr_export.py):
//   header <8sIII> = magic "CSRG0001", num_nodes, num_edges, num_rels (20 bytes, little-endian)
//   per node: str(id), str(kind); per relation: str(name); str = u32 length + UTF-8 bytes
//   row_ptr u32[N+1], col_idx i32[E], edge_rel_id i32[E]      (arrays are unaligned: parsed with memcpy)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "elmd/interface.hpp"

namespace elmd {

struct RelGraph {
  std::vector<std::string> node_id, node_kind, rel_name;
  struct Edge {
    int src, rel, dst;
  };
  std::vector<Edge> edges;
};

struct CsrGraph {  // owning parsed form
  std::vector<std::string> node_id, node_kind, rel_name;
  std::vector<std::uint32_t> row_ptr;
  std::vector<std::int32_t> col_idx, edge_rel_id;
  CsrGraphView view() const;
};

std::vector<unsigned char> csr_export(const RelGraph& g);           // edges are sorted by (src, rel, dst)
bool csr_parse(const unsigned char* data, std::size_t n, CsrGraph* out);  // false on malformed input

}  // namespace elmd
