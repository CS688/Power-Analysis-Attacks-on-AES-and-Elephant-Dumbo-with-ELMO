# Builds aes_elmo.bin, a Cortex-M0 Thumb binary for ELMO.
# Adapted from ELMO Examples/DPATraces/MBedAES/Makefile; uses that example's aes.c/aes.h,
# vector table (vector.o) and linker script, plus ELMO's trigger/IO helper functions.

ELMO_DIR ?= ..
EX_DIR    = $(ELMO_DIR)/Examples/DPATraces/MBedAES

BINARY = aes_elmo

PREFIX  ?= arm-none-eabi
CC      := $(PREFIX)-gcc
OBJCOPY := $(PREFIX)-objcopy
OBJDUMP := $(PREFIX)-objdump

ARCH_FLAGS = -mthumb -mcpu=cortex-m0 -msoft-float
OPT       ?= -Os
CFLAGS    += $(OPT) -g -Wall -fno-common -ffunction-sections -fdata-sections
CFLAGS    += -I$(EX_DIR) -I$(ELMO_DIR)/Examples
LDFLAGS   += --static -nostartfiles -T$(EX_DIR)/MBedAES.ld -Wl,-Map=$(BINARY).map -Wl,--gc-sections
LDLIBS    += -Wl,--start-group -lc -lgcc -lnosys -Wl,--end-group

all: $(BINARY).bin $(BINARY).list

$(BINARY).o: $(BINARY).c
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

$(BINARY).elf: $(BINARY).o
	$(CC) $(LDFLAGS) $(EX_DIR)/vector.o $(ARCH_FLAGS) $< $(ELMO_DIR)/Examples/elmoasmfunctions.o $(LDLIBS) -o $@

$(BINARY).bin: $(BINARY).elf
	$(OBJCOPY) -Obinary $< $@

# Disassembly with source, used to map trace samples back to instructions.
$(BINARY).list: $(BINARY).elf
	$(OBJDUMP) -S $< > $@

clean:
	rm -f $(BINARY).o $(BINARY).elf $(BINARY).bin $(BINARY).list $(BINARY).map

.PHONY: all clean
