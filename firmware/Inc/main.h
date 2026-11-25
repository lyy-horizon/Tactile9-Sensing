#ifndef TACTILE9_MAIN_H
#define TACTILE9_MAIN_H
#include "stm32f1xx_hal.h"
#include "usbd_core.h"
#include "usbd_cdc.h"
#include "usbd_desc.h"
#include <string.h>
extern USBD_HandleTypeDef usb_device;
extern PCD_HandleTypeDef hpcd;
void fatal_error(uint32_t code);
#endif
