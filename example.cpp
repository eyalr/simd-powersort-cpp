#include "fourway.hpp"
#include <cstdio>

int main() {
    // Each pair holds {payload, key}. Preserve payload order on equal keys.
    powersort::Record rows[] = {{10, 2}, {20, 1}, {30, 2}};
    powersort::sort4(rows, 3);
    for (auto row : rows)
        std::printf("key %u  payload %u\n", unsigned(row.key), unsigned(row.payload));
    return (rows[0].payload == 20 && rows[1].payload == 10 &&
            rows[2].payload == 30) ? 0 : 1;
}
