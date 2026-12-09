# NV2A render back end on Vulkan 1.0 (nv2a_vk.h). Built when Vulkan and
# glslang (for the combiner shaders, compiled at run time) are found; a title
# that links it calls nv2a_vk_register() and checks XBOXRECOMP_HAS_VULKAN.
option(XBOXRECOMP_BUILD_VULKAN "Build the NV2A Vulkan back end" ON)
if(NOT XBOXRECOMP_BUILD_VULKAN)
    return()
endif()
find_package(Vulkan QUIET)
find_package(Threads QUIET)
if(XSDK AND XELOADER_GLSLANG_LIB)
    # Xbox 360: vulkan4xenon (Vulkan_LIBRARY) and glslang-xenon as openmw-xenon
    # built them (xbox360/cmake/xeloader-toolchain.cmake). No SPIRV-Tools.
    foreach(_lib glslang glslang-default-resource-limits)
        add_library(glslang::${_lib} STATIC IMPORTED)
        set_target_properties(glslang::${_lib} PROPERTIES
            IMPORTED_LOCATION "${XELOADER_GLSLANG_LIB}/lib${_lib}.a"
            INTERFACE_INCLUDE_DIRECTORIES "${XELOADER_GLSLANG_SRC}")
    endforeach()
    set(glslang_FOUND TRUE)
    set(XELOADER_SPIRV_TOOLS "")
elseif(PS4 AND PS4_VULKAN_DIR)
    # PlayStation 4: PS4-OpenGNM/vulkan-ps4 (Vulkan 1.0 ICD over opengnm +
    # opengnm-psbc) and cross-built glslang (no SPIRV-Tools).
    add_library(Vulkan::Vulkan INTERFACE IMPORTED)
    set_target_properties(Vulkan::Vulkan PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${PS4_VULKAN_DIR}/Vulkan-Headers/include"
        INTERFACE_LINK_LIBRARIES
            "-Wl,--whole-archive;${PS4_VULKAN_DIR}/vulkan-ps4/libvulkan_ps4.a;${PS4_VULKAN_DIR}/opengnm/libopengnm.a;-Wl,--no-whole-archive;${PS4_VULKAN_DIR}/opengnm-psbc/libpsbc.orbis.a;${PS4_VULKAN_DIR}/vulkan-ps4/src/mesa_stubs.orbis.o;-lSceGnmDriver;-lSceVideoOut")
    set(Vulkan_FOUND TRUE)
    find_package(glslang CONFIG QUIET)
    set(XELOADER_SPIRV_TOOLS "")
elseif(WIN32)
    # Windows (cmake/build-windows.sh): glslang cross-built without the
    # optimizer, so no SPIRV-Tools; the C++ runtime comes with the toolchain.
    find_package(glslang CONFIG QUIET)
    set(XELOADER_SPIRV_TOOLS "")
else()
    find_package(glslang CONFIG QUIET)
    set(XELOADER_SPIRV_TOOLS SPIRV-Tools-opt SPIRV-Tools)
endif()
if(NOT Vulkan_FOUND OR NOT glslang_FOUND)
    message(STATUS "xboxrecomp: NV2A Vulkan back end off (Vulkan ${Vulkan_FOUND}, glslang ${glslang_FOUND})")
    return()
endif()
message(STATUS "xboxrecomp: NV2A Vulkan back end on")

add_library(xbox_nv2a_vk STATIC nv2a_vk.c nv2a_vk_shader.c)
if(XSDK OR CMAKE_C_FLAGS MATCHES "NV2A_VPROG_PC_TEST")
    # Xbox 360 (or a PC test build of it): each vertex program as a shader of its own (xost can't take the interpreter shader).
    target_sources(xbox_nv2a_vk PRIVATE nv2a_vk_vprog.c)
endif()
target_include_directories(xbox_nv2a_vk
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernel)
target_compile_definitions(xbox_nv2a_vk INTERFACE XBOXRECOMP_HAS_VULKAN=1)
# glslang is C++: its static archives need the C++ runtime at the final link,
# which is a C one.
if(PS4)
    target_link_libraries(xbox_nv2a_vk PUBLIC
        Vulkan::Vulkan glslang::glslang glslang::glslang-default-resource-limits
        -lc++ -lc++abi -lunwind -lm)
else()
    target_link_libraries(xbox_nv2a_vk PUBLIC
        Vulkan::Vulkan glslang::glslang glslang::glslang-default-resource-limits
        ${XELOADER_SPIRV_TOOLS} $<$<NOT:$<PLATFORM_ID:Windows>>:stdc++> $<$<NOT:$<PLATFORM_ID:Windows>>:m>)
endif()
