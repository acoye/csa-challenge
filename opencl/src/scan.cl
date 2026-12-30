// One work-item per connection, in order of arrival. Rank zero is the
// origin, so one atomic minimum selects both a time and its incoming train.
__kernel void scan(__global const uint4 *connections,
                   __global const uint *previous, __global uint *best,
                   __global uint *bounds, uint target, uint start) {
    const uint i = get_global_id(0);
    const uint4 c = connections[i];
    const uint from = c.x, to = c.y, departure = c.z, cutoff = c.w;
    const uint rank = i + 1;
    if (departure < start || previous[from] > cutoff || rank >= previous[to])
        return;

    if (atomic_min(best + to, rank) > rank) {
        // Only later arrivals can use this improvement. Once we reach
        // the target, only earlier arrivals can improve its route.
        atomic_min(bounds, rank);
        if (to == target)
            atomic_min(bounds + 1, i);
    }
}
