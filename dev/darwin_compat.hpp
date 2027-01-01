// Linux file hints that gufo's mapped_file.cpp uses and macOS lacks.
#pragma once
#include <fcntl.h>
#if !defined(O_DIRECT)
#define O_DIRECT 0
#endif
#if !defined(POSIX_FADV_RANDOM)
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
inline int posix_fadvise(int, off_t, off_t, int) { return 0; }
#endif
