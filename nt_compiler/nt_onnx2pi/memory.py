"""Stage 3, memory planning: every activation gets a fixed offset in one static arena.
- aliases cost nothing: Reshape/Flatten/Squeeze/Unsqueeze outputs share their input's buffer; each input of a
  channel Concat is written straight into its slice of the output (pixel stride = total channels); an elementwise
  op whose input dies there runs in place.
- buffers whose lifetimes do not overlap share memory (greedy, largest first).
- --persistent turns sharing and in-place updates off: every tensor keeps its own buffer across frames, so a
  sparse/incremental engine (SIGE-style) can use the previous frame's activations as caches.
"""
from .layout import BINARY, UNARY

ALIAS_OPS = {"Reshape", "Flatten", "Squeeze", "Unsqueeze"}
STRIDED_WRITERS = {"Conv", "ConvTranspose", "MaxPool", "AveragePool", "Resize", "DepthToSpace", "SpaceToDepth",
                   "ChannelAffine", "Pad", "ToNHWC"} | UNARY | BINARY


def make_views(g, persistent=False):
    prod, cons = g.producers(), g.consumers()
    # Channel concat without copies. Later concats first, so a concat that feeds another concat is itself a slice.
    for n in reversed(g.nodes):
        if n.op != "Concat" or g.t(n.outputs[0]).layout != "nhwc":
            continue
        if n.outputs[0] == g.output:
            continue
        base, ps = n.outputs[0], g.pstride(n.outputs[0])
        skip, off, seen = [], 0, set()
        for i in n.inputs:
            t = g.t(i)
            p = prod.get(i)
            ok = (i not in seen and i not in (g.input, g.output) and t.view_of is None and p is not None
                  and p.op in STRIDED_WRITERS and all(c.op != "Concat" or c is n for c in cons.get(i, []))
                  and not (p.op in UNARY | BINARY and t.layout != "nhwc"))
            if ok:
                t.view_of, t.view_off, t.pstride = base, off, ps
                skip.append(i)
            seen.add(i)
            off += t.shape[1]
        n.attrs["aliased"] = skip
    # Reshape-like ops on dense logical tensors: the output is the same memory.
    for n in g.nodes:
        if n.op in ALIAS_OPS:
            x, y = g.t(n.inputs[0]), g.t(n.outputs[0])
            if x.layout == "logical" and not x.pstride:
                y.view_of, y.view_off = n.inputs[0], 0
                n.attrs["alias"] = True
    if persistent:
        return
    # In place: an elementwise op whose dense input buffer is not read afterwards writes over it.
    last_use = {}
    for k, n in enumerate(g.nodes):
        for i in n.inputs:
            if i is not None and g.is_dyn(i):
                last_use[i] = k
    root_last = {}
    for name, k in last_use.items():
        r = g.root(name)
        root_last[r] = max(root_last.get(r, -1), k)
    for k, n in enumerate(g.nodes):
        if not (n.op in UNARY or n.op in BINARY or n.op == "ChannelAffine"):
            continue
        yn = n.outputs[0]
        y = g.t(yn)
        if y.view_of is not None or yn == g.output:
            continue
        for i in g.dyn_inputs(n):
            t, r = g.t(i), g.root(i)
            if (not t.pstride and g.offset(i) == 0 and t.layout == y.layout and g.t(r).numel == y.numel
                    and r not in (g.input, g.output) and i != g.output and root_last.get(r) == k):
                y.view_of, y.view_off = r, 0
                root_last[r] = max(k, last_use.get(yn, k))
                break


def plan(g, persistent=False):
    """Returns ({root tensor: arena offset in floats}, arena size in floats)."""
    start, end = {}, {}

    def touch(name, t):
        r = g.root(name)
        start[r] = min(start.get(r, t), t)
        end[r] = max(end.get(r, t), t)

    touch(g.input, -1)
    for k, n in enumerate(g.nodes):
        for i in n.inputs:
            if i is not None and g.is_dyn(i):
                touch(i, k)
        for o in n.outputs:
            if o:
                touch(o, k)
    touch(g.output, len(g.nodes))
    size = {r: (g.t(r).numel + 15) // 16 * 16 for r in start}
    offsets, top = {}, 0
    if persistent:
        for r in sorted(start, key=lambda r: start[r]):
            offsets[r], top = top, top + size[r]
        return offsets, top
    placed = []
    for r in sorted(start, key=lambda r: (-size[r], start[r])):
        busy = sorted((offsets[q], offsets[q] + size[q]) for q in placed if start[q] <= end[r] and start[r] <= end[q])
        off = 0
        for a, b in busy:
            if off + size[r] <= a:
                break
            off = max(off, b)
        offsets[r] = off
        top = max(top, off + size[r])
        placed.append(r)
    return offsets, top
