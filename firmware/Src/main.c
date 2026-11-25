/* Tactile9 bring-up firmware. Raw ADC counts, not calibrated force. */
#include "main.h"

USBD_HandleTypeDef usb_device;
static ADC_HandleTypeDef adc;
static uint8_t rx_buffer[64], tx_buffer[128];
static volatile uint8_t dtr, header_pending;
static uint8_t line_coding[7] = {0x00,0xc2,0x01,0x00,0x00,0x00,0x08};

/* Fixed SRAM diagnostic block at 0x20000000 for SWD inspection. */
typedef struct {
  uint32_t magic, version, error, sequence, milliseconds, usb_state;
  uint32_t sensor[9];
} Diagnostic;
__attribute__((section(".diag"),used)) volatile Diagnostic diagnostic;

/* User-confirmed reversed numbering: sensor 1=PB0 ... sensor 9=PA0. */
static const uint32_t adc_channels[9] = {
  ADC_CHANNEL_8,ADC_CHANNEL_7,ADC_CHANNEL_6,ADC_CHANNEL_5,ADC_CHANNEL_4,
  ADC_CHANNEL_3,ADC_CHANNEL_2,ADC_CHANNEL_1,ADC_CHANNEL_0
};

void SysTick_Handler(void) { HAL_IncTick(); }
void USB_LP_CAN1_RX0_IRQHandler(void) { HAL_PCD_IRQHandler(&hpcd); }
void HardFault_Handler(void) { fatal_error(90); }

void fatal_error(uint32_t code) {
  diagnostic.error=code;
  __disable_irq();
  for (;;) {
    GPIOC->ODR ^= GPIO_PIN_13;
    for (volatile uint32_t wait=0; wait<200000; ++wait) __NOP();
  }
}

static void gpio_init(void) {
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOC_CLK_ENABLE();
  GPIO_InitTypeDef gpio={0};
  HAL_GPIO_WritePin(GPIOC,GPIO_PIN_13,GPIO_PIN_SET);
  gpio.Pin=GPIO_PIN_13; gpio.Mode=GPIO_MODE_OUTPUT_PP;
  gpio.Pull=GPIO_NOPULL; gpio.Speed=GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOC,&gpio);
  gpio.Pin=0x00ff; gpio.Mode=GPIO_MODE_ANALOG;
  HAL_GPIO_Init(GPIOA,&gpio);
  gpio.Pin=GPIO_PIN_0;
  HAL_GPIO_Init(GPIOB,&gpio);
}

static void clock_init(void) {
  RCC_OscInitTypeDef osc={0};
  RCC_ClkInitTypeDef clk={0};
  RCC_PeriphCLKInitTypeDef periph={0};
  osc.OscillatorType=RCC_OSCILLATORTYPE_HSE;
  osc.HSEState=RCC_HSE_ON;
  osc.HSEPredivValue=RCC_HSE_PREDIV_DIV1;
  osc.PLL.PLLState=RCC_PLL_ON;
  osc.PLL.PLLSource=RCC_PLLSOURCE_HSE;
  osc.PLL.PLLMUL=RCC_PLL_MUL9;
  if(HAL_RCC_OscConfig(&osc)!=HAL_OK) fatal_error(1);
  clk.ClockType=RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK|RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  clk.SYSCLKSource=RCC_SYSCLKSOURCE_PLLCLK;
  clk.AHBCLKDivider=RCC_SYSCLK_DIV1;
  clk.APB1CLKDivider=RCC_HCLK_DIV2;
  clk.APB2CLKDivider=RCC_HCLK_DIV1;
  if(HAL_RCC_ClockConfig(&clk,FLASH_LATENCY_2)!=HAL_OK) fatal_error(2);
  periph.PeriphClockSelection=RCC_PERIPHCLK_USB|RCC_PERIPHCLK_ADC;
  periph.UsbClockSelection=RCC_USBCLKSOURCE_PLL_DIV1_5;
  periph.AdcClockSelection=RCC_ADCPCLK2_DIV6;
  if(HAL_RCCEx_PeriphCLKConfig(&periph)!=HAL_OK) fatal_error(3);
}

static void adc_init(void) {
  __HAL_RCC_ADC1_CLK_ENABLE();
  adc.Instance=ADC1;
  adc.Init.ScanConvMode=ADC_SCAN_DISABLE;
  adc.Init.ContinuousConvMode=DISABLE;
  adc.Init.DiscontinuousConvMode=DISABLE;
  adc.Init.ExternalTrigConv=ADC_SOFTWARE_START;
  adc.Init.DataAlign=ADC_DATAALIGN_RIGHT;
  adc.Init.NbrOfConversion=1;
  if(HAL_ADC_Init(&adc)!=HAL_OK) fatal_error(10);
  if(HAL_ADCEx_Calibration_Start(&adc)!=HAL_OK) fatal_error(11);
}

static uint16_t read_channel(uint32_t channel) {
  ADC_ChannelConfTypeDef cfg={0};
  cfg.Channel=channel;
  cfg.Rank=ADC_REGULAR_RANK_1;
  cfg.SamplingTime=ADC_SAMPLETIME_239CYCLES_5;
  if(HAL_ADC_ConfigChannel(&adc,&cfg)!=HAL_OK) fatal_error(12);
  uint32_t sum=0;
  /* Discard first sample after switching, then average four samples. */
  for(unsigned i=0;i<5;++i) {
    if(HAL_ADC_Start(&adc)!=HAL_OK) fatal_error(13);
    if(HAL_ADC_PollForConversion(&adc,10)!=HAL_OK) fatal_error(14);
    uint32_t sample=HAL_ADC_GetValue(&adc);
    if(HAL_ADC_Stop(&adc)!=HAL_OK) fatal_error(15);
    if(i) sum+=sample;
  }
  return (uint16_t)((sum+2)/4);
}

static int8_t cdc_init(void) {
  dtr=0; header_pending=1;
  USBD_CDC_SetTxBuffer(&usb_device,tx_buffer,0);
  USBD_CDC_SetRxBuffer(&usb_device,rx_buffer);
  return USBD_OK;
}
static int8_t cdc_deinit(void) { dtr=0; header_pending=1; return USBD_OK; }
static int8_t cdc_control(uint8_t cmd,uint8_t *buf,uint16_t len) {
  if(cmd==CDC_SET_LINE_CODING && len==7) memcpy(line_coding,buf,7);
  else if(cmd==CDC_GET_LINE_CODING && len==7) memcpy(buf,line_coding,7);
  else if(cmd==CDC_SET_CONTROL_LINE_STATE) {
    uint8_t new_dtr=(uint8_t)(((USBD_SetupReqTypedef *)(void *)buf)->wValue&1U);
    if(new_dtr && !dtr) header_pending=1;
    dtr=new_dtr;
  }
  return USBD_OK;
}
static int8_t cdc_receive(uint8_t *buf,uint32_t *len) {
  (void)len;
  USBD_CDC_SetRxBuffer(&usb_device,buf);
  USBD_CDC_ReceivePacket(&usb_device);
  return USBD_OK;
}
static USBD_CDC_ItfTypeDef cdc_callbacks={cdc_init,cdc_deinit,cdc_control,cdc_receive};

static void usb_init(void) {
  /* Force re-enumeration on boards with a fixed external 1.5k D+ pull-up. */
  GPIO_InitTypeDef gpio={0};
  HAL_GPIO_WritePin(GPIOA,GPIO_PIN_12,GPIO_PIN_RESET);
  gpio.Pin=GPIO_PIN_12; gpio.Mode=GPIO_MODE_OUTPUT_OD;
  gpio.Pull=GPIO_NOPULL; gpio.Speed=GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA,&gpio);
  HAL_Delay(100);
  if(USBD_Init(&usb_device,&VCP_Desc,0)!=USBD_OK) fatal_error(20);
  if(USBD_RegisterClass(&usb_device,&USBD_CDC)!=USBD_OK) fatal_error(21);
  if(USBD_CDC_RegisterInterface(&usb_device,&cdc_callbacks)!=USBD_OK) fatal_error(22);
  if(USBD_Start(&usb_device)!=USBD_OK) fatal_error(23);
}

static char *append_u32(char *dest,uint32_t value) {
  char digits[10]; unsigned count=0;
  do { digits[count++]=(char)('0'+value%10U); value/=10U; } while(value);
  while(count) *dest++=digits[--count];
  return dest;
}

static void transmit_frame(uint32_t timestamp) {
  static const char header[]="seq,t_ms,s1,s2,s3,s4,s5,s6,s7,s8,s9\r\n";
  char row[96]; char *end=row;
  end=append_u32(end,diagnostic.sequence); *end++=',';
  end=append_u32(end,timestamp);
  for(unsigned i=0;i<9;++i) { *end++=','; end=append_u32(end,diagnostic.sensor[i]); }
  *end++='\r'; *end++='\n';
  /* USB reset interrupts cannot invalidate pClassData during submission. */
  uint32_t mask=__get_PRIMASK(); __disable_irq();
  USBD_CDC_HandleTypeDef *cdc=(USBD_CDC_HandleTypeDef *)usb_device.pClassData;
  if(dtr && usb_device.dev_state==USBD_STATE_CONFIGURED && cdc && !cdc->TxState) {
    uint16_t length;
    if(header_pending) { length=sizeof(header)-1; memcpy(tx_buffer,header,length); }
    else { length=(uint16_t)(end-row); memcpy(tx_buffer,row,length); }
    USBD_CDC_SetTxBuffer(&usb_device,tx_buffer,length);
    if(USBD_CDC_TransmitPacket(&usb_device)==USBD_OK) header_pending=0;
  }
  __set_PRIMASK(mask);
}

int main(void) {
  memset((void *)&diagnostic,0,sizeof(diagnostic));
  diagnostic.magic=0x39544354; /* 'TCT9' */
  diagnostic.version=0x00010000;
  HAL_Init(); gpio_init(); clock_init(); adc_init(); usb_init();
  uint32_t last_frame=HAL_GetTick(),last_led=last_frame;
  for(;;) {
    uint32_t now=HAL_GetTick();
    if((uint32_t)(now-last_frame)>=20U) {
      last_frame=now;
      for(unsigned i=0;i<9;++i) diagnostic.sensor[i]=read_channel(adc_channels[i]);
      diagnostic.sequence++;
      diagnostic.milliseconds=now;
      diagnostic.usb_state=usb_device.dev_state;
      transmit_frame(now);
    }
    if((uint32_t)(now-last_led)>=500U) {
      last_led=now; HAL_GPIO_TogglePin(GPIOC,GPIO_PIN_13);
    }
    __WFI();
  }
}
