/* MCPX Ethernet controller (nForce MAC, "nvnet") at 0xFEF00000, with the
 * host side through libslirp: a NAT'd network (10.0.2.0/24, DHCP and DNS
 * from 10.0.2.2/.3) that needs no privileges.
 *
 * A title's XNET library is statically linked and drives these registers
 * itself, so the network exists for it only if they do. RECOMP_NET=0 turns
 * the model off (the aperture is then blank memory: no adapter). */
#ifndef XBOXRECOMP_NVNET_H
#define XBOXRECOMP_NVNET_H

#include <stdint.h>

#define XBOX_NIC_BASE   0xFEF00000u
#define XBOX_NIC_SIZE   0x00000400u     /* the register block; one page is trapped */

void xbox_NicInit(void);
int  xbox_NicOwnsAddress(uint32_t xbox_va);
/* From the SIGSEGV handler: emulate the faulting access. 1 = handled. */
int  xbox_NicHandleMmio(void *ucontext, uint32_t xbox_va);
/* The factory MAC address the EEPROM reports (XC_FACTORY_ETHERNET_ADDR). */
void xbox_NicMacAddress(uint8_t mac[6]);

#endif
