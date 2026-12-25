"""Exact minimum set cover, tuned for small dense batches.

Reads /input/<id>.in and writes /output/<id>.out when run by the grader;
falls back to stdin/stdout for local testing.
"""
import os
import sys


def solve_one(universe, masks):
    full = (1 << universe) - 1
    union = 0
    uniq = []
    seen = set()
    for m in masks:
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
            union |= m
    if union != full:
        return -1
    if full in seen:
        return 1

    # Drop dominated sets: a set contained in another is never needed.
    # Largest first, so a kept set can only dominate smaller ones.  To
    # avoid an all-pairs scan, only kept sets sharing the candidate's
    # rarest element can possibly contain it.
    uniq.sort(key=int.bit_count, reverse=True)

    # Cheap bounds first: counting lower bound (fewest largest sets
    # whose sizes reach U) and greedy upper bound.  When they meet,
    # no further work is needed.
    total = 0
    lower = 0
    for m in uniq:
        total += m.bit_count()
        lower += 1
        if total >= universe:
            break
    uncovered = full
    upper = 0
    while uncovered:
        best = 0
        best_gain = -1
        for m in uniq:
            gain = (m & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best = m
        uncovered &= ~best
        upper += 1
    if lower >= upper:
        return upper

    by_elem = [[] for _ in range(universe)]
    for m in uniq:
        x = m
        while x:
            b = x & -x
            by_elem[b.bit_length() - 1].append(m)
            x ^= b
    sets = []
    for m in uniq:
        # rarest element of m (fewest sets contain it)
        x = m
        rare = None
        rare_n = 1 << 30
        while x:
            b = x & -x
            e = b.bit_length() - 1
            n = len(by_elem[e])
            if n < rare_n:
                rare_n = n
                rare = e
                if n == 1:
                    break
            x ^= b
        dominated = False
        for other in by_elem[rare]:
            if other is not m and other.bit_count() >= m.bit_count() \
                    and m | other == other:
                # equal-size container means equal set; dedup handled it
                if other != m:
                    dominated = True
                    break
        if not dominated:
            sets.append(m)

    sizes = [m.bit_count() for m in sets]
    max_size = sizes[0]

    # Element -> indices of sets covering it; conflict mask per element
    # (elements sharing some set with it), for the packing bound.
    elem_sets = [[] for _ in range(universe)]
    conflict = [0] * universe
    for i, m in enumerate(sets):
        x = m
        while x:
            b = x & -x
            e = b.bit_length() - 1
            elem_sets[e].append(i)
            conflict[e] |= m
            x ^= b
    # Elements in increasing degree: branching and packing both prefer
    # the most constrained elements first.
    order = sorted(range(universe), key=lambda e: len(elem_sets[e]))

    order_bits = [(1 << e, conflict[e]) for e in order]

    def packing_bound(unc, cap=99):
        """Greedy maximal set of uncovered elements, no two sharing a
        subset; each needs its own subset in any cover."""
        blocked = 0
        count = 0
        for bit, conf in order_bits:
            if unc & bit and not blocked & bit:
                count += 1
                if count > cap:
                    return count
                blocked |= conf
        return count

    pack = packing_bound(full)
    if pack > lower:
        lower = pack

    # Fractional packing (LP-dual) weights: w[e] >= 0 with the weights
    # inside any one subset summing to at most 1, so the total weight
    # of the uncovered elements lower-bounds the subsets still needed.
    # Greedily raise each element's weight, most constrained first,
    # until some subset containing it is saturated.
    residual = [1.0] * len(sets)
    weight = [0.0] * universe
    for e in order:
        w = min(residual[i] for i in elem_sets[e])
        if w > 0.0:
            weight[e] = w
            for i in elem_sets[e]:
                residual[i] -= w
    total_weight = sum(weight)
    wlower = int(total_weight + 0.999999)
    if wlower > lower:
        lower = wlower
    if lower >= upper:
        return upper

    failed = {}  # uncovered mask -> largest budget known insufficient

    def can_cover(unc, budget):
        if not unc:
            return True
        if budget == 0:
            return False
        prev = failed.get(unc)
        if prev is not None and prev >= budget:
            return False
        cnt = unc.bit_count()
        # Counting bound with the largest set size.
        if cnt > budget * max_size:
            failed[unc] = -(-cnt // max_size) - 1
            return False
        if budget == 1:
            ok = False
            for m in sets:
                if m & unc == unc:
                    ok = True
                    break
            if not ok:
                failed[unc] = 1
            return ok
        if packing_bound(unc, budget) > budget:
            failed[unc] = budget
            return False
        # Branch on the uncovered element covered by fewest sets.
        branch_elem = -1
        for e in order:
            if unc >> e & 1:
                branch_elem = e
                break
        # A candidate must cover enough new elements that the rest can
        # still fit in the remaining budget at max_size apiece.
        min_gain = cnt - (budget - 1) * max_size
        cands = []
        for i in elem_sets[branch_elem]:
            m = sets[i]
            gain = (m & unc).bit_count()
            if gain >= min_gain:
                cands.append((gain, unc & ~m))
        cands.sort(reverse=True)
        tried = []
        for gain, rest in cands:
            # Skip a candidate whose newly covered part is contained in
            # an already-tried candidate's (its rest is a superset).
            skip = False
            for t in tried:
                if t | rest == rest:
                    skip = True
                    break
            if skip:
                continue
            tried.append(rest)
            if can_cover(rest, budget - 1):
                return True
        if failed.get(unc, -1) < budget:
            failed[unc] = budget
        return False

    for k in range(lower, upper):
        if can_cover(full, k):
            return k
    return upper


def main():
    inp = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            inp = "/input/" + name
            out_path = "/output/" + name[:-3] + ".out"
            break
    if inp is not None:
        with open(inp, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    pos = 1
    answers = []
    for _ in range(nums[0]):
        universe = nums[pos]
        count = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve_one(universe, masks)))
    text = "\n".join(answers) + "\n"
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
