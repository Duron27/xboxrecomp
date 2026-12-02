/**
 * NV2A render back end on Vulkan 1.0: the register combiners, textures,
 * depth, stencil and blending on the GPU, in place of the executor's CPU
 * rasteriser. See nv2a_vk.c.
 */
#ifndef XBOXRECOMP_NV2A_VK_H
#define XBOXRECOMP_NV2A_VK_H

/* Make the device and register the back end with the pushbuffer executor.
 * Call before the title starts. Returns 0, registering nothing (the CPU
 * rasteriser stays), when there is no usable Vulkan device. */
int nv2a_vk_register(void);

/* Before exiting the title: wait out the frame being shown, show no more. */
void nv2a_vk_display_stop(void);

#endif
