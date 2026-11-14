// hoist-init: move everything that doesn't depend on exec inputs into init.
//
// Hoistable ops come from computeHoistability (constants, static allocs incl.
// the static arena, constant views, kernels on constants). After moving:
// - hoisted values still used by exec become state (init returns them,
//   exec receives them as `state(...)` args under fresh value ids);
// - a `buffer.free` of a hoisted value moves to init if nothing in exec uses
//   the value anymore (init-only temporaries), otherwise it's dropped (the
//   buffer lives as long as the model).
#include <algorithm>
#include <vector>

#include "analysis.h"
#include "lokinfer/compiler/passes.h"

namespace lk {

namespace {
Status hoistRegion(Model& m, Region& ex) {
  Hoistability h = computeHoistability(m, ex);

  // Values used by ops that stay in exec (frees excluded).
  std::vector<uint8_t> usedByExec(m.numValues(), 0);
  for (size_t i = 0; i < ex.ops.size(); ++i) {
    const Op& op = ex.ops[i];
    if (h.op[i] || op.kind == OpKind::BufferFree) continue;
    for (ValueId v : op.operands) usedByExec[v] = 1;
    for (ValueId v : op.outs) usedByExec[v] = 1;
  }

  Op initReturn = std::move(m.init.ops.back());
  m.init.ops.pop_back();
  size_t numHoisted = 0;
  for (bool b : h.op) numHoisted += b;
  m.init.ops.reserve(m.init.ops.size() + numHoisted + ex.ops.size() / 8 + 1);  // + init-only frees
  // Ops staying in exec are compacted in place (no second op list).
  size_t w = 0;
  for (size_t i = 0; i < ex.ops.size(); ++i) {
    Op& op = ex.ops[i];
    if (h.op[i]) {
      m.init.ops.push_back(std::move(op));
    } else if (op.kind == OpKind::BufferFree && h.values[op.operands[0]]) {
      if (!usedByExec[op.operands[0]]) m.init.ops.push_back(std::move(op));
      // else: dropped, the buffer is model-lifetime state.
    } else {
      if (w != i) ex.ops[w] = std::move(op);
      ++w;
    }
  }
  ex.ops.erase(ex.ops.begin() + static_cast<std::ptrdiff_t>(w), ex.ops.end());
  std::vector<Op>& keep = ex.ops;

  // Hoisted values used in exec become state, in first-use order.
  std::vector<ValueId> toState(m.numValues(), kNoValue);  // (new state values are never hoisted themselves)
  auto mapValue = [&](ValueId& v) {
    if (v >= h.values.size() || !h.values[v]) return;
    if (toState[v] == kNoValue) {
      toState[v] = m.newValue(m.typeOf(v), m.nameOf(v));
      initReturn.operands.push_back(v);
      ex.state.push_back(toState[v]);
    }
    v = toState[v];
  };
  for (Op& op : keep) {
    for (ValueId& v : op.operands) mapValue(v);
    for (ValueId& v : op.outs) mapValue(v);
  }
  m.init.ops.push_back(std::move(initReturn));
  return Status::ok();
}
bool sameAttrs(const Op& a, const Op& b) {
  if (a.attrs.size() != b.attrs.size()) return false;
  for (size_t i = 0; i < a.attrs.size(); ++i)
    if (a.attrs[i].name != b.attrs[i].name || !(a.attrs[i].attr.value == b.attrs[i].attr.value)) return false;
  return a.ints == b.ints && a.data == b.data && a.dims == b.dims && a.symbols.empty() && b.symbols.empty();
}

// Multi-entry models: two entries hoisting the same weight work (the same external constant, the same kernel on it)
// would compute it twice in init and keep both results. Merges, in init: const.external ops of one binding name and
// type; then kernels with identical name, attrs and (merged) operands whose outs are init-allocated buffers written by
// no other init op and whose operands are immutable (constants or such merged-eligible results). The duplicate's
// buffer.alloc and kernel are dropped; init's return refers to the survivor (both entries' state slots alias it).
void cseInit(Model& m) {
  std::vector<Op>& ops = m.init.ops;
  std::vector<ValueId> repl(m.numValues(), kNoValue);
  auto R = [&](ValueId v) { return v < repl.size() && repl[v] != kNoValue ? repl[v] : v; };
  std::vector<uint32_t> writers(m.numValues(), 0);
  std::vector<int> allocOp(m.numValues(), -1);
  for (size_t i = 0; i < ops.size(); ++i) {
    for (ValueId v : ops[i].outs) ++writers[v];
    if (ops[i].kind == OpKind::BufferAlloc && !ops[i].hasFlag("persistent") && !ops[i].hasFlag("output"))
      allocOp[ops[i].results[0]] = int(i);
  }
  std::vector<uint8_t> immutable(m.numValues(), 0), drop(ops.size(), 0);
  std::vector<int> seen;  // indices of candidate ops (const.external / eligible kernels), in order
  for (size_t i = 0; i < ops.size(); ++i) {
    Op& op = ops[i];
    if (op.kind == OpKind::BufferFree) continue;  // rewritten below (which free survives depends on the original)
    for (ValueId& v : op.operands) v = R(v);
    for (ValueId& v : op.outs) v = R(v);
    if (op.kind == OpKind::ConstExternal || op.kind == OpKind::ConstInternal || op.kind == OpKind::ConstInline) {
      immutable[op.results[0]] = 1;
      if (op.kind != OpKind::ConstExternal) continue;
      for (int j : seen) {
        const Op& o = ops[size_t(j)];
        if (o.kind == OpKind::ConstExternal && o.name == op.name && m.typeOf(o.results[0]) == m.typeOf(op.results[0]) &&
            sameAttrs(o, op)) {
          repl[op.results[0]] = o.results[0];
          drop[i] = 1;
          break;
        }
      }
      if (!drop[i]) seen.push_back(int(i));
      continue;
    }
    if (op.kind != OpKind::Kernel || op.outs.empty() || op.attr("inout") || op.attr("inplace")) continue;
    bool ok = true;
    for (ValueId v : op.operands) ok = ok && immutable[v];
    for (ValueId v : op.outs) ok = ok && writers[v] == 1 && allocOp[v] >= 0;
    if (!ok) continue;
    for (ValueId v : op.outs) immutable[v] = 1;  // written once, here, from immutable inputs
    for (int j : seen) {
      const Op& o = ops[size_t(j)];
      if (o.kind != OpKind::Kernel || o.name != op.name || o.operands != op.operands || o.outs.size() != op.outs.size() ||
          !sameAttrs(o, op))
        continue;
      bool sameTypes = true;
      for (size_t k = 0; k < op.outs.size(); ++k) sameTypes = sameTypes && m.typeOf(o.outs[k]) == m.typeOf(op.outs[k]);
      if (!sameTypes) continue;
      for (size_t k = 0; k < op.outs.size(); ++k) {
        repl[op.outs[k]] = o.outs[k];
        drop[size_t(allocOp[op.outs[k]])] = 1;
      }
      drop[i] = 1;
      break;
    }
    if (!drop[i]) seen.push_back(int(i));
  }
  // Frees: a merged value must live as long as its last user, so the survivor's free is dropped and the duplicate's
  // (later) free kept, now on the survivor; a value init returns is never freed.
  std::vector<uint8_t> merged(m.numValues(), 0), returned(m.numValues(), 0);
  for (size_t v = 0; v < repl.size(); ++v)
    if (repl[v] != kNoValue) merged[repl[v]] = 1;
  for (ValueId& v : ops.back().operands) returned[v = R(v)] = 1;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].kind != OpKind::BufferFree) continue;
    const ValueId orig = ops[i].operands[0], v = R(orig);
    ops[i].operands[0] = v;
    if (returned[v] || (merged[v] && orig == v)) drop[i] = 1;
  }
  size_t w = 0;
  for (size_t i = 0; i < ops.size(); ++i)
    if (!drop[i]) {
      if (w != i) ops[w] = std::move(ops[i]);
      ++w;
    }
  ops.erase(ops.begin() + static_cast<std::ptrdiff_t>(w), ops.end());
}
}  // namespace

// Multi-entry models: init's results are every entry's state, positionally. Hoisting from one entry appends init
// results and state to that entry; every other entry gets an unused state value of the same type at that position.
Status hoistInit(Model& m) {
  const auto regions = m.execRegions();
  for (Region* r : regions) {
    const size_t before = m.init.ops.back().operands.size();
    LK_RETURN_IF_ERROR(hoistRegion(m, *r));
    const std::vector<ValueId>& res = m.init.ops.back().operands;
    for (Region* other : regions)
      if (other != r)
        for (size_t i = before; i < res.size(); ++i) other->state.push_back(m.newValue(m.typeOf(res[i]), m.nameOf(res[i])));
  }
  if (regions.size() > 1) cseInit(m);
  return Status::ok();
}

}  // namespace lk
