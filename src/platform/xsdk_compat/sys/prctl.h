/* xsdk_compat: no prctl. */
#ifndef XSDK_COMPAT_PRCTL_H
#define XSDK_COMPAT_PRCTL_H
#define PR_SET_TSC 26
#define PR_TSC_ENABLE 1
#define PR_SET_NAME 15
#define PR_SET_PDEATHSIG 1
static inline int prctl(int o, ...) { (void)o; return -1; }
#endif
