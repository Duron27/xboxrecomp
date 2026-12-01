/* xsdk_compat: no signals carrying machine context on the 360. Code using it
 * is the native build's fault handling, never reached there. */
#ifndef XSDK_COMPAT_UCONTEXT_H
#define XSDK_COMPAT_UCONTEXT_H
typedef struct { unsigned long uc_dummy; } mcontext_t;
typedef struct ucontext_t { mcontext_t uc_mcontext; } ucontext_t;
#endif
