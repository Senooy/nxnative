// Negative filter for shader_split.py's generic byte search. Every four-byte
// prefix contains a pair starting at a multiple of three. Check just those
// pairs, then the possible prefixes. Python checks the full signatures.
#include <stddef.h>
#include <string.h>

int dm_shader_prefix(const unsigned char *data, size_t size, const unsigned char *pairs,
                     const unsigned char *prefixes, size_t count) {
    for (size_t i = 0; i + 1 < size; i += 3) {
        unsigned positions = pairs[(data[i] << 8) | data[i + 1]];
        if (!positions) continue;
        for (size_t j = 0; j <= 2 && j <= i; ++j) {
            if (!(positions & (1u << j)) || size - (i - j) < 4) continue;
            for (size_t k = 0; k < count; ++k)
                if (!memcmp(data + i - j, prefixes + 4 * k, 4)) return 1;
        }
    }
    return 0;
}
