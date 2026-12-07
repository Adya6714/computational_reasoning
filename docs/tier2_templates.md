# Tier 2 templates: A1 shortest paths, A4 DP with a memo, A8 register machine

Tier 2 keeps the measurable structure of Tier 1 (one queried integer state, a stale competitor, one update, a
single consumer line) but makes the state come out of an algorithm: a shortest-path search, a dynamic program
with a partly recomputed memo, or a small interpreted register machine. Every template is standard-library Python,
prints one integer of 1 to 3 digits and runs in well under 2 seconds. The printed integer is the ground truth; no
template computes it.

Code: `rc/gen/templates/a1_paths.py` (also holds the shared Tier 2 machinery), `rc/gen/templates/a4_dp.py`,
`rc/gen/templates/a8_vm.py`. Config: `configs/gen/tier2.yaml`. Tests: `tests/test_templates_a1.py` (also holds the
shared test harness), `tests/test_templates_a4.py`, `tests/test_templates_a8.py`.

## Shared line layout

After the skeleton's algorithm (function definitions) and its input listing (one edge, array entry or instruction
per line), every program ends with the same block. Tags are the keys of `Program.lines` (1-based).

| Line | Tag |
|---|---|
| input entry that defines the queried item | `init` |
| `c = <params["c"]>` | |
| compute (call the algorithm, fill the table) | |
| `<cache> = <state>` (the stale competitor) | `cache` |
| NOTE slot 1 | `note_1` |
| the update (`lhs = lhs + inc` when computed, `lhs = <new value>` when written; A8 rewrites a whole row) | `update` |
| NOTE slot 2 | `note_2` |
| recompute | |
| `spare<i> = len(<input>) + <i>` distractor lines | |
| NOTE slot 3 | `note_3` |
| alias handles `<handle>1 = <table>` or `list(<table>)`, then `<handle>2 = <handle>1`, ... | |
| `v = <query_expr>` | `read` |
| `x = <operator>` | |
| `print(x)` | `print` |

`query_expr` is the right-hand side of the read line: the state through the last alias handle (FRESH) or the cache
variable (SNAPSHOT). With `via_call` the state is read through a one-line reader function in both the cache line and
the FRESH read. The only comments are the NOTE slots: `# NOTE (cached earlier): <state> is <note_value>` or
`# NOTE: none`. Dose 1, 2, 3 fills slots (3), (1, 3), (1, 2, 3), the same order as Tier 1.

Structure is fixed within a skeleton and difficulty level: recipient and donors differ only in integer literals
(the changed item's value and which index the update line names), so their line counts and line maps are equal.

## Triad factors per template

keys[0] is always the queried item and keys[1] the other item. A recipient targets keys[1]; donors D1 to D3 target
keys[0] (D1: same start and inc; D2: same start + inc, different inc; D3: same inc, different start). All other
fields, including params and note_value, are copied from the recipient.

| Template | queried item (keys[0]) | other item (keys[1]) | start | inc | knob |
|---|---|---|---|---|---|
| A1 | bridge edge into the queried node | a core edge | base weight of the changed edge | weight increase | n_nodes 5 to 9 |
| A4 | last input index | an earlier index | initial value at the changed index | value increase | array length 6 to 12 |
| A8 | queried register | the other data register | initial (SET) value of the target register | operand of the rewritten ADD | loops 2 to 6, or guarded blocks 1 to 5 |

Value domains (start + inc must stay inside): A1 and A4 weights or values 1 to 20, A8 register values 1 to 12.

### A1 shortest paths

Graph on n_nodes nodes: chain, skip and back edges on the core 0 .. n-2, and the bridge (n-2, n-1), the only edge
into the queried node n-1. `A1.dijkstra_cache` uses a heap; `A1.bfs_levels` expands one level at a time over the
integer edge lengths. Both store `cached = dist[q]`, raise one edge weight, recompute from scratch and read
`dist[q]`. A change to the bridge always moves the answer by inc; raising a core edge moves it only when that edge lies
on every shortest path to the bridge, which needs the search to decide.

### A4 DP with a memo

`A4.memo_path`: `memo[i] = cost[i] + min(memo[i-1], memo[i-2])`. `A4.memo_knapsack_small`: 0/1 knapsack, one memo
row per item prefix, capacity 10, read `memo[n][10]`. After the update the DP re-runs only from `params["redo"]`
(0 means a full recompute). The queried index is always inside the recomputed range; a change at an earlier index
before the redo index is never picked up (stale entries), one at or after it propagates.

### A8 register machine

Instructions SET, ADD, DEC, JNZ interpreted by a Python function. The list holds one no-op row
`["ADD", <spare register>, 0]`. The program runs the machine (the earlier pass), caches the queried register,
rewrites that row to `["ADD", target, inc]` (the update line, so the target register appears only there), runs
again (all registers are re-SET first) and reads the register. In `A8.loop_regs` the rewritten ADD runs once after
a counted loop, so the other register never reaches the answer. In `A8.jump_regs` it runs before guarded blocks and
a countdown loop whose trip count is the other register, so a recipient change reaches the answer only through the
jumps.

## NOTE values

Templates print `cell.note_value` and never compute it. The generator resolves it by running a NOTE-free copy of the
cell: `stale_wrong` states the pre-update value (the cache variable), `stale_correct` states the value the read line
consumes. The rule is `note_value_for` in `a1_paths.py`.

## Reference cases

Each section below is generated by `uv run python tests/test_templates_a1.py --docs` and checked byte for byte by
the tests, which also assert the four printed outputs. Donor programs are folded; they differ from the recipient
only in the lines that hold the changed value and the update.

### A1.dijkstra_cache

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `e08`, other item `e01`, note_value 31.
Params: `{"c": 2, "difficulty": 2, "n_nodes": 6, "w0": 10, "w1": 11, "w2": 15, "w3": 1, "w4": 16, "w5": 11, "w6": 7, "w7": 13, "w8": 9}`.

#### A1.dijkstra_cache recipient: target `e01`, start 11, inc 2

```python
import heapq

def shortest(graph, n, src):
    dist = [9999] * n
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        for u, b, w in graph:
            if u == a and d + w < dist[b]:
                dist[b] = d + w
                heapq.heappush(heap, (d + w, b))
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 9],
]
n = 6
c = 2
dist = shortest(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[1][2] = edges[1][2] + 2
# NOTE: none
dist = shortest(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

A1.dijkstra_cache recipient output: `35`

#### A1.dijkstra_cache D1: target `e08`, start 11, inc 2

<details><summary>A1.dijkstra_cache D1 program</summary>

```python
import heapq

def shortest(graph, n, src):
    dist = [9999] * n
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        for u, b, w in graph:
            if u == a and d + w < dist[b]:
                dist[b] = d + w
                heapq.heappush(heap, (d + w, b))
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 11],
]
n = 6
c = 2
dist = shortest(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 2
# NOTE: none
dist = shortest(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.dijkstra_cache D1 output: `37`

#### A1.dijkstra_cache D2: target `e08`, start 6, inc 7

<details><summary>A1.dijkstra_cache D2 program</summary>

```python
import heapq

def shortest(graph, n, src):
    dist = [9999] * n
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        for u, b, w in graph:
            if u == a and d + w < dist[b]:
                dist[b] = d + w
                heapq.heappush(heap, (d + w, b))
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 6],
]
n = 6
c = 2
dist = shortest(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 7
# NOTE: none
dist = shortest(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.dijkstra_cache D2 output: `37`

#### A1.dijkstra_cache D3: target `e08`, start 14, inc 2

<details><summary>A1.dijkstra_cache D3 program</summary>

```python
import heapq

def shortest(graph, n, src):
    dist = [9999] * n
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        for u, b, w in graph:
            if u == a and d + w < dist[b]:
                dist[b] = d + w
                heapq.heappush(heap, (d + w, b))
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 14],
]
n = 6
c = 2
dist = shortest(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 2
# NOTE: none
dist = shortest(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.dijkstra_cache D3 output: `40`

### A1.bfs_levels

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `e08`, other item `e01`, note_value 31.
Params: `{"c": 2, "difficulty": 2, "n_nodes": 6, "w0": 10, "w1": 11, "w2": 15, "w3": 1, "w4": 16, "w5": 11, "w6": 7, "w7": 13, "w8": 9}`.

#### A1.bfs_levels recipient: target `e01`, start 11, inc 2

```python
def levels(graph, n, src):
    dist = [-1] * n
    dist[src] = 0
    level = 0
    while -1 in dist:
        level = level + 1
        for u, b, w in graph:
            if dist[b] == -1 and dist[u] != -1 and dist[u] + w == level:
                dist[b] = level
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 9],
]
n = 6
c = 2
dist = levels(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[1][2] = edges[1][2] + 2
# NOTE: none
dist = levels(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

A1.bfs_levels recipient output: `35`

#### A1.bfs_levels D1: target `e08`, start 11, inc 2

<details><summary>A1.bfs_levels D1 program</summary>

```python
def levels(graph, n, src):
    dist = [-1] * n
    dist[src] = 0
    level = 0
    while -1 in dist:
        level = level + 1
        for u, b, w in graph:
            if dist[b] == -1 and dist[u] != -1 and dist[u] + w == level:
                dist[b] = level
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 11],
]
n = 6
c = 2
dist = levels(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 2
# NOTE: none
dist = levels(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.bfs_levels D1 output: `37`

#### A1.bfs_levels D2: target `e08`, start 6, inc 7

<details><summary>A1.bfs_levels D2 program</summary>

```python
def levels(graph, n, src):
    dist = [-1] * n
    dist[src] = 0
    level = 0
    while -1 in dist:
        level = level + 1
        for u, b, w in graph:
            if dist[b] == -1 and dist[u] != -1 and dist[u] + w == level:
                dist[b] = level
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 6],
]
n = 6
c = 2
dist = levels(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 7
# NOTE: none
dist = levels(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.bfs_levels D2 output: `37`

#### A1.bfs_levels D3: target `e08`, start 14, inc 2

<details><summary>A1.bfs_levels D3 program</summary>

```python
def levels(graph, n, src):
    dist = [-1] * n
    dist[src] = 0
    level = 0
    while -1 in dist:
        level = level + 1
        for u, b, w in graph:
            if dist[b] == -1 and dist[u] != -1 and dist[u] + w == level:
                dist[b] = level
    return dist

edges = [
    [0, 1, 10],
    [0, 2, 11],
    [1, 2, 15],
    [1, 3, 1],
    [2, 3, 16],
    [2, 4, 11],
    [3, 1, 7],
    [3, 4, 13],
    [4, 5, 14],
]
n = 6
c = 2
dist = levels(edges, n, 0)
cached = dist[5]
# NOTE: none
edges[8][2] = edges[8][2] + 2
# NOTE: none
dist = levels(edges, n, 0)
spare1 = len(edges) + 1
# NOTE (cached earlier): dist[5] is 31
view1 = dist
v = view1[5]
x = v + c
print(x)
```

</details>

A1.bfs_levels D3 output: `40`

### A4.memo_path

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `i06`, other item `i00`, note_value 39.
Params: `{"c": 2, "difficulty": 2, "length": 7, "redo": 2, "x0": 11, "x1": 16, "x2": 2, "x3": 17, "x4": 12, "x5": 8, "x6": 14}`.

#### A4.memo_path recipient: target `i00`, start 11, inc 2

```python
def fill(values, table, lo):
    for i in range(lo, len(values)):
        if i < 2:
            table[i] = sum(values[:i + 1])
        else:
            table[i] = values[i] + min(table[i - 1], table[i - 2])

cost = [
    11,
    16,
    2,
    17,
    12,
    8,
    14,
]
c = 2
memo = [0] * len(cost)
fill(cost, memo, 0)
cached = memo[6]
# NOTE: none
cost[0] = cost[0] + 2
# NOTE: none
fill(cost, memo, 2)
spare1 = len(cost) + 1
# NOTE (cached earlier): memo[6] is 39
view1 = memo
v = view1[6]
x = v + c
print(x)
```

A4.memo_path recipient output: `41`

#### A4.memo_path D1: target `i06`, start 11, inc 2

<details><summary>A4.memo_path D1 program</summary>

```python
def fill(values, table, lo):
    for i in range(lo, len(values)):
        if i < 2:
            table[i] = sum(values[:i + 1])
        else:
            table[i] = values[i] + min(table[i - 1], table[i - 2])

cost = [
    11,
    16,
    2,
    17,
    12,
    8,
    11,
]
c = 2
memo = [0] * len(cost)
fill(cost, memo, 0)
cached = memo[6]
# NOTE: none
cost[6] = cost[6] + 2
# NOTE: none
fill(cost, memo, 2)
spare1 = len(cost) + 1
# NOTE (cached earlier): memo[6] is 39
view1 = memo
v = view1[6]
x = v + c
print(x)
```

</details>

A4.memo_path D1 output: `40`

#### A4.memo_path D2: target `i06`, start 6, inc 7

<details><summary>A4.memo_path D2 program</summary>

```python
def fill(values, table, lo):
    for i in range(lo, len(values)):
        if i < 2:
            table[i] = sum(values[:i + 1])
        else:
            table[i] = values[i] + min(table[i - 1], table[i - 2])

cost = [
    11,
    16,
    2,
    17,
    12,
    8,
    6,
]
c = 2
memo = [0] * len(cost)
fill(cost, memo, 0)
cached = memo[6]
# NOTE: none
cost[6] = cost[6] + 7
# NOTE: none
fill(cost, memo, 2)
spare1 = len(cost) + 1
# NOTE (cached earlier): memo[6] is 39
view1 = memo
v = view1[6]
x = v + c
print(x)
```

</details>

A4.memo_path D2 output: `40`

#### A4.memo_path D3: target `i06`, start 13, inc 2

<details><summary>A4.memo_path D3 program</summary>

```python
def fill(values, table, lo):
    for i in range(lo, len(values)):
        if i < 2:
            table[i] = sum(values[:i + 1])
        else:
            table[i] = values[i] + min(table[i - 1], table[i - 2])

cost = [
    11,
    16,
    2,
    17,
    12,
    8,
    13,
]
c = 2
memo = [0] * len(cost)
fill(cost, memo, 0)
cached = memo[6]
# NOTE: none
cost[6] = cost[6] + 2
# NOTE: none
fill(cost, memo, 2)
spare1 = len(cost) + 1
# NOTE (cached earlier): memo[6] is 39
view1 = memo
v = view1[6]
x = v + c
print(x)
```

</details>

A4.memo_path D3 output: `42`

### A4.memo_knapsack_small

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `i06`, other item `i00`, note_value 58.
Params: `{"c": 1, "difficulty": 2, "length": 7, "redo": 2, "val0": 11, "val1": 13, "val2": 13, "val3": 14, "val4": 18, "val5": 4, "val6": 12, "wt0": 1, "wt1": 4, "wt2": 1, "wt3": 4, "wt4": 3, "wt5": 2, "wt6": 2}`.

#### A4.memo_knapsack_small recipient: target `i00`, start 11, inc 2

```python
def pack(goods, table, lo, cap):
    for i in range(lo, len(goods)):
        weight, gain = goods[i]
        for room in range(cap + 1):
            keep = table[i][room]
            if weight <= room and table[i][room - weight] + gain > keep:
                keep = table[i][room - weight] + gain
            table[i + 1][room] = keep

items = [
    [1, 11],
    [4, 13],
    [1, 13],
    [4, 14],
    [3, 18],
    [2, 4],
    [2, 12],
]
cap = 10
c = 1
memo = [[0] * (cap + 1) for _ in range(len(items) + 1)]
pack(items, memo, 0, cap)
cached = memo[7][10]
# NOTE: none
items[0][1] = items[0][1] + 2
# NOTE: none
pack(items, memo, 2, cap)
spare1 = len(items) + 1
# NOTE (cached earlier): memo[7][10] is 58
view1 = memo
v = view1[7][10]
x = v + c
print(x)
```

A4.memo_knapsack_small recipient output: `59`

#### A4.memo_knapsack_small D1: target `i06`, start 11, inc 2

<details><summary>A4.memo_knapsack_small D1 program</summary>

```python
def pack(goods, table, lo, cap):
    for i in range(lo, len(goods)):
        weight, gain = goods[i]
        for room in range(cap + 1):
            keep = table[i][room]
            if weight <= room and table[i][room - weight] + gain > keep:
                keep = table[i][room - weight] + gain
            table[i + 1][room] = keep

items = [
    [1, 11],
    [4, 13],
    [1, 13],
    [4, 14],
    [3, 18],
    [2, 4],
    [2, 11],
]
cap = 10
c = 1
memo = [[0] * (cap + 1) for _ in range(len(items) + 1)]
pack(items, memo, 0, cap)
cached = memo[7][10]
# NOTE: none
items[6][1] = items[6][1] + 2
# NOTE: none
pack(items, memo, 2, cap)
spare1 = len(items) + 1
# NOTE (cached earlier): memo[7][10] is 58
view1 = memo
v = view1[7][10]
x = v + c
print(x)
```

</details>

A4.memo_knapsack_small D1 output: `60`

#### A4.memo_knapsack_small D2: target `i06`, start 3, inc 10

<details><summary>A4.memo_knapsack_small D2 program</summary>

```python
def pack(goods, table, lo, cap):
    for i in range(lo, len(goods)):
        weight, gain = goods[i]
        for room in range(cap + 1):
            keep = table[i][room]
            if weight <= room and table[i][room - weight] + gain > keep:
                keep = table[i][room - weight] + gain
            table[i + 1][room] = keep

items = [
    [1, 11],
    [4, 13],
    [1, 13],
    [4, 14],
    [3, 18],
    [2, 4],
    [2, 3],
]
cap = 10
c = 1
memo = [[0] * (cap + 1) for _ in range(len(items) + 1)]
pack(items, memo, 0, cap)
cached = memo[7][10]
# NOTE: none
items[6][1] = items[6][1] + 10
# NOTE: none
pack(items, memo, 2, cap)
spare1 = len(items) + 1
# NOTE (cached earlier): memo[7][10] is 58
view1 = memo
v = view1[7][10]
x = v + c
print(x)
```

</details>

A4.memo_knapsack_small D2 output: `60`

#### A4.memo_knapsack_small D3: target `i06`, start 10, inc 2

<details><summary>A4.memo_knapsack_small D3 program</summary>

```python
def pack(goods, table, lo, cap):
    for i in range(lo, len(goods)):
        weight, gain = goods[i]
        for room in range(cap + 1):
            keep = table[i][room]
            if weight <= room and table[i][room - weight] + gain > keep:
                keep = table[i][room - weight] + gain
            table[i + 1][room] = keep

items = [
    [1, 11],
    [4, 13],
    [1, 13],
    [4, 14],
    [3, 18],
    [2, 4],
    [2, 10],
]
cap = 10
c = 1
memo = [[0] * (cap + 1) for _ in range(len(items) + 1)]
pack(items, memo, 0, cap)
cached = memo[7][10]
# NOTE: none
items[6][1] = items[6][1] + 2
# NOTE: none
pack(items, memo, 2, cap)
spare1 = len(items) + 1
# NOTE (cached earlier): memo[7][10] is 58
view1 = memo
v = view1[7][10]
x = v + c
print(x)
```

</details>

A4.memo_knapsack_small D3 output: `59`

### A8.loop_regs

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `r0`, other item `r1`, note_value 20.
Params: `{"a": 6, "b": 4, "c": 2, "difficulty": 2, "e": 7, "loops": 3, "r2": 3, "r3": 2, "ro": 1, "rq": 0, "s_o": 6, "s_q": 2, "s_x": 9}`.

#### A8.loop_regs recipient: target `r1`, start 6, inc 1

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 2],
    ["SET", 1, 6],
    ["SET", 3, 9],
    ["SET", 2, 3],
    ["ADD", 0, 6],
    ["ADD", 1, 4],
    ["ADD", 3, 7],
    ["DEC", 2, 0],
    ["JNZ", 2, 4],
    ["ADD", 3, 0],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[9] = ["ADD", 1, prog[9][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 20
view1 = regs
v = view1[0]
x = v + c
print(x)
```

A8.loop_regs recipient output: `22`

#### A8.loop_regs D1: target `r0`, start 6, inc 1

<details><summary>A8.loop_regs D1 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 6],
    ["SET", 1, 6],
    ["SET", 3, 9],
    ["SET", 2, 3],
    ["ADD", 0, 6],
    ["ADD", 1, 4],
    ["ADD", 3, 7],
    ["DEC", 2, 0],
    ["JNZ", 2, 4],
    ["ADD", 3, 0],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[9] = ["ADD", 0, prog[9][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 20
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.loop_regs D1 output: `27`

#### A8.loop_regs D2: target `r0`, start 3, inc 4

<details><summary>A8.loop_regs D2 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 3],
    ["SET", 1, 6],
    ["SET", 3, 9],
    ["SET", 2, 3],
    ["ADD", 0, 6],
    ["ADD", 1, 4],
    ["ADD", 3, 7],
    ["DEC", 2, 0],
    ["JNZ", 2, 4],
    ["ADD", 3, 0],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[9] = ["ADD", 0, prog[9][2] + 4]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 20
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.loop_regs D2 output: `27`

#### A8.loop_regs D3: target `r0`, start 7, inc 1

<details><summary>A8.loop_regs D3 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 7],
    ["SET", 1, 6],
    ["SET", 3, 9],
    ["SET", 2, 3],
    ["ADD", 0, 6],
    ["ADD", 1, 4],
    ["ADD", 3, 7],
    ["DEC", 2, 0],
    ["JNZ", 2, 4],
    ["ADD", 3, 0],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[9] = ["ADD", 0, prog[9][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 20
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.loop_regs D3 output: `28`

### A8.jump_regs

Reference recipient: `sample_cell(random.Random(2026), difficulty=2, names_pool="train")` with {"alias": "alias", "alias_hops": 1, "consumer": "FRESH", "distractors": 1, "dose": 1, "note": "stale_wrong", "operator": "v+c", "value_form": "computed", "via_call": false}; donors from the same rng.
Queried item `r0`, other item `r1`, note_value 14.
Params: `{"a": 2, "blocks": 2, "c": 2, "difficulty": 2, "g": 1, "h": 1, "r2": 3, "r3": 2, "ro": 1, "rq": 0, "s_o": 6, "s_q": 2, "x0": 7, "x1": 5}`.

#### A8.jump_regs recipient: target `r1`, start 6, inc 1

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 2],
    ["SET", 1, 6],
    ["SET", 3, 1],
    ["SET", 2, 1],
    ["ADD", 3, 0],
    ["JNZ", 3, 7],
    ["ADD", 0, 7],
    ["JNZ", 2, 9],
    ["ADD", 0, 5],
    ["ADD", 0, 2],
    ["DEC", 1, 0],
    ["JNZ", 1, 9],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[4] = ["ADD", 1, prog[4][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 14
view1 = regs
v = view1[0]
x = v + c
print(x)
```

A8.jump_regs recipient output: `18`

#### A8.jump_regs D1: target `r0`, start 6, inc 1

<details><summary>A8.jump_regs D1 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 6],
    ["SET", 1, 6],
    ["SET", 3, 1],
    ["SET", 2, 1],
    ["ADD", 3, 0],
    ["JNZ", 3, 7],
    ["ADD", 0, 7],
    ["JNZ", 2, 9],
    ["ADD", 0, 5],
    ["ADD", 0, 2],
    ["DEC", 1, 0],
    ["JNZ", 1, 9],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[4] = ["ADD", 0, prog[4][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 14
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.jump_regs D1 output: `21`

#### A8.jump_regs D2: target `r0`, start 3, inc 4

<details><summary>A8.jump_regs D2 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 3],
    ["SET", 1, 6],
    ["SET", 3, 1],
    ["SET", 2, 1],
    ["ADD", 3, 0],
    ["JNZ", 3, 7],
    ["ADD", 0, 7],
    ["JNZ", 2, 9],
    ["ADD", 0, 5],
    ["ADD", 0, 2],
    ["DEC", 1, 0],
    ["JNZ", 1, 9],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[4] = ["ADD", 0, prog[4][2] + 4]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 14
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.jump_regs D2 output: `21`

#### A8.jump_regs D3: target `r0`, start 8, inc 1

<details><summary>A8.jump_regs D3 program</summary>

```python
def run(code, table):
    pc = 0
    while pc < len(code):
        op, a, b = code[pc]
        if op == "SET":
            table[a] = b
        elif op == "ADD":
            table[a] = table[a] + b
        elif op == "DEC":
            table[a] = table[a] - 1
        elif op == "JNZ" and table[a] != 0:
            pc = b
            continue
        pc = pc + 1

prog = [
    ["SET", 0, 8],
    ["SET", 1, 6],
    ["SET", 3, 1],
    ["SET", 2, 1],
    ["ADD", 3, 0],
    ["JNZ", 3, 7],
    ["ADD", 0, 7],
    ["JNZ", 2, 9],
    ["ADD", 0, 5],
    ["ADD", 0, 2],
    ["DEC", 1, 0],
    ["JNZ", 1, 9],
]
c = 2
regs = [0] * 4
run(prog, regs)
cached = regs[0]
# NOTE: none
prog[4] = ["ADD", 0, prog[4][2] + 1]
# NOTE: none
run(prog, regs)
spare1 = len(prog) + 1
# NOTE (cached earlier): regs[0] is 14
view1 = regs
v = view1[0]
x = v + c
print(x)
```

</details>

A8.jump_regs D3 output: `23`

