# MCPX APU Emulation Library
# Extracted from xemu (https://github.com/xemu-project/xemu)
#
# Voice Processor (VP): ADPCM/PCM decode, sample mixing, envelopes, filters
# Global Processor (GP) and Encode Processor (EP): DSP56300s, emulated when
# XBOXRECOMP_DSP names an engine (apu_dsp_core.h); otherwise a passthrough
# mixdown of the VP's bins.

add_library(xbox_apu STATIC
    apu_core.c
    apu_vp.c
    apu_dsp.c
    apu_dsp_engine.c
    apu_dsp_jit.c
    apu_mmio_hook.c
    apu_xaudio2.c
    apu_sdl2.c
    apu_wav.c
)

target_include_directories(xbox_apu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# qemu_shim.h lives in nv2a/ - shared QEMU type abstraction
target_include_directories(xbox_apu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../nv2a
)

if(MSVC)
    target_compile_options(xbox_apu PRIVATE
        /W3
        /wd4244  # conversion warnings (float/double/int)
        /wd4146  # unary minus on unsigned
        /wd4267  # size_t to int conversion
    )
    target_compile_definitions(xbox_apu PRIVATE
        _CRT_SECURE_NO_WARNINGS
        _USE_MATH_DEFINES
    )
endif()

if(WIN32)
    # xaudio2_8 for XAudio2Create, which apu_xaudio2.c calls directly.
    # It was missing: nothing had ever referenced this library from a linked
    # target, so the archive was built and never pulled in, and the first
    # target to actually call into the APU failed at link with an undefined
    # XAudio2Create rather than at build time here.
    target_link_libraries(xbox_apu PRIVATE platform kernel32 winmm xaudio2_8 ole32)
else()
    # POSIX (macOS, Linux): platform layer (Win32 primitives on POSIX),
    # SDL2 for the audio device (apu_sdl2.c) and libm
    find_package(SDL2 REQUIRED)
    target_link_libraries(xbox_apu PRIVATE platform SDL2::SDL2 m)
endif()

# ── DSP56300 engine for the GP/EP ──────────────────────────────────────────
#   jit   xemu's dsp56300 library (MIT): a prebuilt static library per host,
#         third_party/dsp56300/dsp56300-<ver>-<triple>/. x86-64 Linux now.
#   none  passthrough mixdown (and the DirectSound handshake stand-ins).
# The 360 (big-endian PowerPC, xsdk) has no Cranelift backend, so it builds
# with none until it has an engine of its own behind apu_dsp_core.h.
set(_xbr_dsp_default none)
set(_xbr_dsp_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/dsp56300/dsp56300-0.1.3-x86_64-unknown-linux-gnu")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"
   AND EXISTS "${_xbr_dsp_dir}/lib/libdsp56300_emu_ffi.a")
    set(_xbr_dsp_default jit)
endif()
set(XBOXRECOMP_DSP "${_xbr_dsp_default}" CACHE STRING "GP/EP DSP56300 engine: jit or none")
set_property(CACHE XBOXRECOMP_DSP PROPERTY STRINGS jit none)
set(XBOXRECOMP_DSP56300_DIR "${_xbr_dsp_dir}" CACHE PATH "Prebuilt dsp56300 (include/, lib/)")

if(XBOXRECOMP_DSP STREQUAL "jit")
    if(NOT EXISTS "${XBOXRECOMP_DSP56300_DIR}/lib/libdsp56300_emu_ffi.a")
        message(FATAL_ERROR "XBOXRECOMP_DSP=jit needs ${XBOXRECOMP_DSP56300_DIR}/lib/libdsp56300_emu_ffi.a "
            "(github.com/xemu-project/dsp56300 releases, v0.1.3), or XBOXRECOMP_DSP=none")
    endif()
    target_compile_definitions(xbox_apu PRIVATE XBOXRECOMP_DSP_JIT)
    target_include_directories(xbox_apu PRIVATE "${XBOXRECOMP_DSP56300_DIR}/include")
    target_link_libraries(xbox_apu PRIVATE "${XBOXRECOMP_DSP56300_DIR}/lib/libdsp56300_emu_ffi.a"
        pthread dl m)
endif()
message(STATUS "xbox_apu: GP/EP DSP engine = ${XBOXRECOMP_DSP}")
