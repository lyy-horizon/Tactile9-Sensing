#ifndef TACTILE9_USBD_CONF_H
#define TACTILE9_USBD_CONF_H
#include "stm32f1xx_hal.h"
#include <string.h>
#define USBD_MAX_NUM_INTERFACES 2
#define USBD_MAX_NUM_CONFIGURATION 1
#define USBD_MAX_STR_DESC_SIZ 256
#define USBD_SUPPORT_USER_STRING_DESC 0
#define USBD_SELF_POWERED 0
#define USBD_DEBUG_LEVEL 0
#define MAX_STATIC_ALLOC_SIZE 160
void *USBD_static_malloc(uint32_t size);
void USBD_static_free(void *p);
#define USBD_malloc USBD_static_malloc
#define USBD_free USBD_static_free
#define USBD_memset memset
#define USBD_memcpy memcpy
#define USBD_UsrLog(...)
#define USBD_ErrLog(...)
#define USBD_DbgLog(...)
#endif
