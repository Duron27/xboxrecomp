# xsdk_compat

Stub headers for the Xbox 360 (xsdk) build only: on the include path of that
build, never of the PC one. They let the POSIX-only code that the 360 build
never runs compile unchanged -- the fault-trap MMIO paths (the 360 build runs
guest code in the interpreter with direct MMIO and the guest-address table, so
nothing traps), process relaunch, crash dumps. Anything the 360 build does run
lives in real code, not here.
