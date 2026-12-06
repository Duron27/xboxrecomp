cmake_minimum_required(VERSION 3.20)
project(platform C)

# Platform layer
#   xbox_winnt.h   - Win32 / NT type vocabulary (header only)
#   win32_compat.* - POSIX implementation of generic Win32 host primitives
#
# On Windows the real <windows.h> is used, so this is an INTERFACE library
# that only contributes the src/ include path. On Linux it is a real static
# library carrying the POSIX primitive implementations.

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# src/, the directory this one lives in. Resolved relative to here rather than
# via CMAKE_SOURCE_DIR, which points at the *consuming* project's root when a
# game project pulls xboxrecomp in with add_subdirectory() -- the documented
# integration pattern -- and would send "platform/xbox_winnt.h" looking in the
# game's own src/ tree. PROJECT_SOURCE_DIR is no good either: this file
# declares its own project().
get_filename_component(XBOXRECOMP_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# recomp_exit_hook: work that must run when a window ends the process with
# ExitProcess, which skips atexit (recomp_exit_hook.h). A real library on
# every host, carried by platform, so the D3D windows can call it without
# linking the kernel.
add_library(recomp_exit_hook STATIC recomp_exit_hook.c)
target_include_directories(recomp_exit_hook PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# host_time: the host's monotonic clock and the timer thread's sleep
# (host_time.h). A real library on every host, carried by platform to every
# library of the runtime.
add_library(host_time STATIC host_time.c)
target_include_directories(host_time PUBLIC
    ${XBOXRECOMP_SRC_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(WIN32)
    add_library(platform INTERFACE)
    target_link_libraries(platform INTERFACE host_time)
    target_include_directories(platform INTERFACE ${XBOXRECOMP_SRC_DIR})
    target_link_libraries(platform INTERFACE recomp_exit_hook)
else()
    add_library(platform STATIC win32_compat.c)
    target_include_directories(platform PUBLIC
        ${XBOXRECOMP_SRC_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    find_package(Threads REQUIRED)
    target_link_libraries(platform PUBLIC Threads::Threads recomp_exit_hook host_time)
    if(NOT APPLE)
        target_link_libraries(platform PUBLIC m)   # feclearexcept etc.; libSystem has them on macOS
    endif()
    target_compile_options(platform PRIVATE -Wall -Wextra -Wno-unused-parameter -O2)
    if(XSDK)
        # Xbox 360: the POSIX calls newlib on xsdk lacks.
        target_sources(platform PRIVATE xsdk_compat/xsdk_compat.c)
    else()
        # A game run from an Xbox disc image (kernel/xiso.h). Lives with the
        # kernel's file layer but is built here: win32_compat.c's
        # ReadFile/GetFileSize/CloseHandle go through it too, and this library
        # cannot call into the kernel's.
        target_sources(platform PRIVATE ${XBOXRECOMP_SRC_DIR}/kernel/xiso.c host_smb.c)
        # smb:// games read over the network (host_smb.h), for hosts with no
        # desktop to mount a share (the PS4): libsmb2's install prefix. Unset,
        # host_smb.c is stubs and shares go through a mount as before.
        set(XBOXRECOMP_LIBSMB2_DIR "" CACHE PATH "libsmb2 install prefix (include/, lib/libsmb2.a)")
        if(XBOXRECOMP_LIBSMB2_DIR)
            target_compile_definitions(platform PRIVATE RECOMP_HAVE_SMB2)
            target_include_directories(platform PRIVATE ${XBOXRECOMP_LIBSMB2_DIR}/include)
            target_link_libraries(platform PUBLIC ${XBOXRECOMP_LIBSMB2_DIR}/lib/libsmb2.a)
            if(PS4)
                # libsmb2's nonces come from sceRandom, loaded with sceSysmodule;
                # libc's getaddrinfo asks SceNet for the DNS servers.
                target_link_libraries(platform PUBLIC SceRandom SceSysmodule SceNet)
            endif()
        endif()
    endif()
endif()
