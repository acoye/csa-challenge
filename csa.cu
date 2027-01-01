#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Connection {
    unsigned from, to, departure, arrival;
};

// The GPU array is in arrival order. A one-based rank identifies both the
// arrival time and the incoming train. The origin has rank 0.
struct alignas(16) Edge {
    unsigned from, to, departure, cutoff;
};

struct Search {
    const Edge* edges;
    unsigned count, stations;
    unsigned* best;
    unsigned* previous;
    unsigned origin, target, start;
};

__global__ void scan(Search s) {
    auto grid = cooperative_groups::this_grid();
    const size_t tid = grid.thread_rank(), stride = grid.size();
    for (size_t i = tid; i < s.stations; i += stride)
        s.previous[i] = s.best[i] = i == s.origin ? 0 : UINT_MAX;
    // The extra slot records the lowest rank improved this round.
    if (tid == 0) s.best[s.stations] = UINT_MAX;
    grid.sync();

    unsigned first = 0, end = s.count;
    while (first < end) {
        unsigned next = UINT_MAX;
        for (size_t i = first + tid; i < end; i += stride) {
            const Edge c = s.edges[i];
            const unsigned rank = unsigned(i) + 1;
            if (c.departure < s.start || s.previous[c.from] > c.cutoff ||
                rank >= s.previous[c.to])
                continue;
            if (atomicMin(s.best + c.to, rank) > rank)
                next = min(next, rank);
        }
        if (next != UINT_MAX) atomicMin(s.best + s.stations, next);
        grid.sync();

        // Publish a consistent snapshot before checking onward trains.
        for (size_t i = tid; i <= s.stations; i += stride) {
            s.previous[i] = s.best[i];
            if (i == s.stations) s.best[i] = UINT_MAX;
        }
        grid.sync();

        // Only higher ranks can use an improvement. Only lower ranks can
        // beat the destination. If nothing changed, first is UINT_MAX.
        first = s.previous[s.stations];
        end = min(s.count, s.previous[s.target] - 1);
    }
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* data;
    explicit Buffer(size_t n) { check(cudaMalloc(&data, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};

struct Router {
    static constexpr int threads = 256;
    int blocks;
    Buffer<Edge> edges;
    Buffer<unsigned> best, previous;
    std::vector<unsigned> ranks;
    unsigned count;

    Router(const std::vector<Edge>& input, size_t stations)
        : edges(input.size()), best(stations + 1), previous(stations + 1),
          ranks(stations), count(unsigned(input.size())) {
        int cooperative, multiprocessors, resident;
        check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, 0));
        if (!cooperative) throw std::runtime_error("CUDA cooperative launch required");
        // Every block must fit concurrently for the grid-wide barriers.
        check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, scan, threads, 0));
        blocks = std::min(resident * multiprocessors, int((count - 1) / threads + 1));
        check(cudaMemcpy(edges.data, input.data(), count * sizeof(Edge), cudaMemcpyHostToDevice));
    }

    void search(unsigned origin, unsigned target, unsigned start) {
        Search s{edges.data, count, unsigned(ranks.size()), best.data, previous.data,
                 origin, target, start};
        void* args[] = {&s};
        check(cudaLaunchCooperativeKernel((const void*)scan, blocks, threads, args));
        check(cudaMemcpy(ranks.data(), best.data, ranks.size() * sizeof(unsigned),
                         cudaMemcpyDeviceToHost));
    }
};

template<size_t N>
bool readRow(std::array<unsigned, N>& row) {
    std::string line;
    if (!std::getline(std::cin, line)) return false;
    const char* p = line.data();
    const char* end = p + line.size();
    auto skipSpaces = [&] {
        while (p != end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    };
    skipSpaces();
    if (p == end) return false;
    for (unsigned& value : row) {
        auto result = std::from_chars(p, end, value);
        if (result.ec != std::errc()) throw std::runtime_error("invalid input");
        p = result.ptr;
        skipSpaces();
    }
    if (p != end) throw std::runtime_error("extra input");
    return true;
}

int main() try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::unordered_map<unsigned, unsigned> ids;
    std::vector<Connection> rows;
    std::array<unsigned, 4> row;
    while (readRow(row)) {
        auto [from, to, departure, arrival] = row;
        if (arrival < departure || rows.size() >= UINT_MAX - 1)
            throw std::runtime_error("invalid timetable");
        for (unsigned station : {from, to}) {
            if (ids.size() >= UINT_MAX) throw std::runtime_error("too many stations");
            ids.emplace(station, unsigned(ids.size()));
        }
        rows.push_back({from, to, departure, arrival});
    }
    std::array<unsigned, 3> query;
    if (rows.empty()) {
        while (readRow(query)) std::cout << "NO_SOLUTION\n" << std::flush;
        return 0;
    }

    // Break arrival ties by scan order, including for simultaneous transfers.
    std::stable_sort(rows.begin(), rows.end(), [](const Connection& a, const Connection& b) {
        return a.departure < b.departure;
    });
    std::vector<unsigned> order(rows.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return rows[a].arrival < rows[b].arrival;
    });

    std::vector<Edge> edges;
    edges.reserve(order.size());
    for (unsigned i : order) {
        const auto& c = rows[i];
        // Count the arrivals that can feed this departure. An equal-time
        // arrival must come earlier in the sequential scan.
        auto cutoff = std::partition_point(order.begin(), order.end(), [&](unsigned j) {
            return rows[j].arrival < c.departure || (rows[j].arrival == c.departure && j < i);
        });
        edges.push_back({ids.at(c.from), ids.at(c.to), c.departure, unsigned(cutoff - order.begin())});
    }
    Router router(edges, ids.size());
    std::vector<Edge>().swap(edges);

    while (readRow(query)) {
        auto [from, to, start] = query;
        std::vector<Connection> path;
        if (from != to && ids.count(from) && ids.count(to)) {
            router.search(ids.at(from), ids.at(to), start);
            unsigned rank = router.ranks[ids.at(to)];
            while (rank != UINT_MAX && rank != 0) {
                const auto& c = rows[order.at(rank - 1)];
                path.push_back(c);
                unsigned prev = router.ranks[ids.at(c.from)];
                if (prev >= rank) throw std::runtime_error("invalid predecessor");
                rank = prev;
            }
        }
        if (path.empty()) {
            std::cout << "NO_SOLUTION\n";
        } else {
            for (auto it = path.rbegin(); it != path.rend(); ++it)
                std::cout << it->from << ' ' << it->to << ' ' << it->departure << ' ' << it->arrival << '\n';
            std::cout << '\n';
        }
        std::cout.flush();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
