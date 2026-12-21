"""Static placement and row scheduling. All addresses are resolved before execution."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import prod

from .isa import Buffer, Command, Op, Program, SRAM, transfer_op
from .machine import traffic


@dataclass(frozen=True)
class Allocation:
    start: int
    stop: int  # inclusive
    addr: int
    size: int


@dataclass
class Schedule:
    program: Program
    allocations: dict
    origins: list
    tiled: list
    aliases: dict
    useful_macs: int


def order_layers(graph, order):
    """Prefer a ready sole consumer to preserve short chains across branches."""
    if order not in ("graph", "chain"):
        raise ValueError("unknown execution order")
    readers = defaultdict(list)
    for layer in graph.layers:
        for x in layer.inputs:
            readers[x].append(layer)
    remaining = {l.out: l for l in graph.layers}
    ready = {graph.image}
    result = []
    while remaining:
        layer = next(iter(remaining.values()))
        if order == "chain" and result:
            users = readers[result[-1].out]
            if len(users) == 1 and set(users[0].inputs) <= ready:
                layer = users[0]
        if not set(layer.inputs) <= ready:
            raise ValueError(f"unscheduled input for {layer.out}")
        result.append(remaining.pop(layer.out))
        ready.add(layer.out)
    return result, readers


def gaps(placed, start, stop, limit):
    """Find contiguous free regions over an entire closed lifetime."""
    busy = sorted((a.addr, a.addr + a.size) for a in placed
                  if a.start <= stop and start <= a.stop)
    cursor = 0
    for addr, end in busy:
        if cursor < addr:
            yield cursor, addr - cursor
        cursor = max(cursor, end)
    if cursor < limit:
        yield cursor, limit - cursor


def place(graph, layers, capacity, alias, policy):
    sizes = {x: prod(s) for x, s in graph.shapes.items()}
    external = {graph.image, *graph.outputs}
    # Join channels by reserving a single region from the earliest producer
    # until the last use of any slice. Other readers can still access slices.
    aliases = {}
    grouped = set(external)
    if alias:
        for l in layers:
            if (l.op is None and not grouped.intersection((l.out, *l.inputs)) and
                    len(set(l.inputs)) == len(l.inputs)):
                grouped.update((l.out, *l.inputs))
                offset = 0
                for x in l.inputs:
                    aliases[x] = (l.out, offset)
                    offset += sizes[x]
                if offset != sizes[l.out]:
                    raise ValueError("invalid channel join")
    uses = defaultdict(list)
    for i, l in enumerate(layers):
        for x in (l.out, *l.inputs):
            uses[aliases.get(x, (x, 0))[0]].append(i)
    roots = list(uses)
    if policy == "reuse":
        # Approximate saved bytes per byte-cycle of SRAM occupancy.
        roots.sort(key=lambda x: -len(uses[x]) / (uses[x][-1] - uses[x][0] + 1))
    elif policy != "first":
        raise ValueError("unknown placement policy")
    allocations, local = {}, []
    for x in roots:
        start, stop = uses[x][0], uses[x][-1]
        addr = 0  # DDR offsets are bound after tiling.
        if x in external:
            start, stop = 0, len(layers)
        else:
            for offset, size in gaps(local, start, stop, capacity):
                if size >= sizes[x]:
                    local.append(Allocation(start, stop, offset, sizes[x]))
                    addr = SRAM | offset
                    break
        allocations[x] = Allocation(start, stop, addr, sizes[x])
    return allocations, aliases, local


def bind_ddr(allocations, layers, pairs):
    """Skip tiled intermediates. Protect the inputs until all tiles drain."""
    arena = []
    skipped = {layers[i].out for i in pairs}
    for x, a in sorted(allocations.items(), key=lambda item: item[1].start):
        if a.addr & SRAM or x in skipped:
            continue
        # The second convolution starts writing before the first has
        # finished reading its source, unlike whole-tensor execution.
        stop = a.stop + int(a.stop in pairs)
        for offset, size in gaps(arena, a.start, stop, SRAM - 1):
            if size >= a.size:
                allocations[x] = replace(a, addr=offset, stop=stop)
                arena.append(allocations[x])
                break
        else:
            raise ValueError("device memory exhausted")
    return max(a.addr + a.size for a in arena)


def views(graph, allocations, aliases):
    buffers = {}
    for x, shape in graph.shapes.items():
        root, offset = aliases.get(x, (x, 0))
        if root in allocations:
            buffers[x] = Buffer(allocations[root].addr + offset, *shape)
    return buffers


def emit(layer, buffers, joined):
    x = buffers[layer.inputs[0]]
    y = buffers[layer.out]
    if layer.op is None:
        if layer.out in joined:
            return []
        commands, dst = [], y.addr
        for name in layer.inputs:
            buf = buffers[name]
            commands.append(Command(transfer_op(buf.addr, dst), buf.addr, dst, *buf.shape))
            dst += buf.size
        return commands
    if layer.op == Op.CONV:
        return [Command(Op.CONV, x.addr, y.addr, *x.shape, m=y.c, oh=y.h, ow=y.w,
                        k=layer.k, stride=layer.stride, left=layer.left,
                        top=layer.top, params=layer.params)]
    b = buffers[layer.inputs[1]].addr if layer.op == Op.ADD else 0
    return [Command(layer.op, x.addr, y.addr, *x.shape, b=b, params=layer.params)]


def crop(cmd, start, stop):
    """Map output rows [start, stop) to clipped input rows and local padding."""
    raw = start * cmd.stride - cmd.top
    lo = max(0, raw)
    hi = min(cmd.h, (stop - 1) * cmd.stride - cmd.top + cmd.k)
    return lo, hi, replace(cmd, h=hi - lo, top=lo - raw, oh=stop - start)


def tile_pair(a, b, base, size, rows):
    """LOAD -> CONV -> CONV -> STORE. Reuse the load area for final output."""
    # The worst interior halo bounds both clipped edges.
    while rows:
        mh = min(b.h, (rows - 1) * b.stride + b.k)
        ih = min(a.h, (mh - 1) * a.stride + a.k)
        slot = max(ih * a.c * a.w, rows * b.m * b.ow)
        if slot + mh * b.c * b.w <= size:
            break
        rows -= 1
    if not rows:
        return []
    first, middle = SRAM + base, SRAM + base + slot
    commands = []
    for start in range(0, b.oh, rows):
        stop = min(start + rows, b.oh)
        mid_lo, mid_hi, second_cmd = crop(b, start, stop)
        in_lo, _, first_cmd = crop(a, mid_lo, mid_hi)
        commands.extend([
            Command(transfer_op(a.a, first), a.a + in_lo * a.w, first,
                    a.c, first_cmd.h, a.w, pitch=a.h * a.w),
            replace(first_cmd, a=first, dst=middle),
            replace(second_cmd, a=middle, dst=first),
            Command(transfer_op(first, b.dst), first, b.dst + start * b.ow,
                    b.m, stop - start, b.ow, b=b.oh * b.ow),
        ])
    return commands


def cost(commands, constants):
    return sum(sum(t[k] for k in ("ddr_read", "ddr_write", "constants", "command_bytes"))
               for t in (traffic(cmd, constants) for cmd in commands))


def pin_weights(program, budget):
    """Pack whole convolution records by read frequency, then by size."""
    if not budget:
        return program
    reads = Counter(cmd.params for cmd in program.commands if cmd.op == Op.CONV)
    records = {cmd.params: cmd.constant_bytes(program.constants) for cmd in program.commands
               if cmd.op in (Op.CONV, Op.ADD, Op.MAP)}
    offsets, blob = {}, bytearray()

    def append(pos):
        offsets[pos] = len(blob)
        blob.extend(program.constants[pos:pos + records[pos]])

    for pos in sorted(reads, key=lambda p: (-reads[p], -records[p])):
        if len(blob) + records[pos] <= budget:
            append(pos)
    resident = len(blob)
    for pos in records:
        if pos not in offsets:
            append(pos)
    commands = tuple(replace(c, params=offsets[c.params])
                     if c.op in (Op.CONV, Op.ADD, Op.MAP) else c for c in program.commands)
    return replace(program, sram=program.sram + budget, commands=commands,
                   constants=bytes(blob), resident=resident)


def choose_pairs(graph, layers, readers, buffers, aliases, local, capacity, tile_rows):
    pairs = {}
    for i, (producer, consumer) in enumerate(zip(layers, layers[1:])):
        x = producer.out
        if (i - 1 in pairs or producer.op != Op.CONV or consumer.op != Op.CONV or
                readers[x] != [consumer] or x in graph.outputs or x in aliases or
                buffers[x].addr & SRAM):
            continue
        a, = emit(producer, buffers, set())
        b, = emit(consumer, buffers, set())
        if a.w % 4 or b.ow % 4 or (a.a & SRAM and a.inputs[0].overlaps(b.output)):
            continue
        base, size = max(gaps(local, i, i + 1, capacity), key=lambda t: t[1], default=(0, 0))
        layout = base, size, min(tile_rows, b.oh)
        trial = tile_pair(a, b, *layout)
        if trial and cost(trial, graph.constants) < cost([a, b], graph.constants):
            pairs[i] = layout
    return pairs


def schedule(graph, capacity, tile_rows=0, order="graph", alias=True, policy="first", pin=0):
    if not 0 <= pin <= capacity < SRAM or tile_rows < 0:
        raise ValueError("invalid SRAM or row budget")
    capacity -= pin
    layers, readers = order_layers(graph, order)
    allocations, aliases, local = place(graph, layers, capacity, alias, policy)
    pairs = choose_pairs(graph, layers, readers, views(graph, allocations, aliases),
                         aliases, local, capacity, tile_rows) if tile_rows else {}
    ddr = bind_ddr(allocations, layers, pairs)
    buffers = views(graph, allocations, aliases)
    joined = {root for root, _ in aliases.values()}
    commands, origins, tiled = [], [], []
    for i, layer in enumerate(layers):
        if i - 1 in pairs:
            continue
        step = emit(layer, buffers, joined)
        if i in pairs:
            other = layers[i + 1]
            second, = emit(other, buffers, joined)
            step = tile_pair(step[0], second, *pairs[i])
            count = len(step) // 4
            tiled.append((layer.out, count))
            del allocations[layer.out]
            origins.extend([layer.out, layer.out, other.out, other.out] * count)
        else:
            origins.extend([layer.out] * len(step))
        commands.extend(step)
    program = Program(capacity, ddr, buffers[graph.image], tuple(buffers[x] for x in graph.outputs),
                      tuple(commands), graph.constants)
    program = pin_weights(program, pin)
    program.check()
    useful = sum(prod(graph.shapes[l.out]) * graph.shapes[l.inputs[0]][0] * l.k**2
                 for l in layers if l.op == Op.CONV)
    return Schedule(program, allocations, origins, tiled, aliases, useful)
