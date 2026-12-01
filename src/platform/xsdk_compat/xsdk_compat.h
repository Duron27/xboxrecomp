/* xsdk_compat: force-included (-include) into every file of the Xbox 360
 * build. Small POSIX gaps that the shared code would otherwise need #ifs
 * for; behaviour the 360 build relies on stays in real code. */
#ifndef XSDK_COMPAT_H
#define XSDK_COMPAT_H
#ifdef __XSDK__
#include <sys/mman.h>
#include <sys/stat.h>
/* Fixed-address reservations belong to the native PC build's offset
 * model; the 360 build uses the guest-address table and never asks. */
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0
#endif
/* No symbolic links on the console's file systems. */
#define lstat stat
#endif
#endif
