#include <stdint.h>
#include <stdio.h>
// Blood's Vec destructor passes capacity and stride to buf_free_sized.
void report_drop(uint64_t ptr, uint64_t cap, uint64_t stride) {
    if (ptr > 1 && cap) fprintf(stderr, "D %lu %lu\n", cap, stride);
}
