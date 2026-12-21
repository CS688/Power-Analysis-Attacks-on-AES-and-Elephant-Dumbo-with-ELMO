# Builds elephant_elmo.bin, a Cortex-M0 Thumb binary for ELMO: the Elephant-160 (Dumbo) v2
# reference implementation (ref/, with two trigger hooks added) plus the harness elephant_elmo.c.
# Same setup as the AES build: the MBedAES example's vector table (vector.o) and linker script,
# plus ELMO's trigger/IO helper functions.
#
#   make            -> elephant_elmo.bin + elephant_elmo.list (disassembly with source)
#   make kat        -> builds the same sources natively and checks them against the official
#                      test vectors (hooks disabled); run this once after changing ref/

ELMO_DIR ?= ../..
EX_DIR    = $(ELMO_DIR)/Examples/DPATraces/MBedAES

BINARY = elephant_elmo
REF    = ref

PREFIX  ?= arm-none-eabi
CC      := $(PREFIX)-gcc
OBJCOPY := $(PREFIX)-objcopy
OBJDUMP := $(PREFIX)-objdump

ARCH_FLAGS = -mthumb -mcpu=cortex-m0 -msoft-float
OPT       ?= -O3
CFLAGS    += $(OPT) -g -Wall -fno-common -ffunction-sections -fdata-sections
CFLAGS    += -DELMO_TARGET -I$(REF) -I$(EX_DIR) -I$(ELMO_DIR)/Examples
LDFLAGS   += --static -nostartfiles -T$(EX_DIR)/MBedAES.ld -Wl,-Map=$(BINARY).map -Wl,--gc-sections
LDLIBS    += -Wl,--start-group -lc -lgcc -lnosys -Wl,--end-group

OBJS = $(BINARY).o $(REF)/encrypt.o $(REF)/spongent.o
HDRS = $(REF)/elmo_hooks.h $(REF)/elephant_160.h $(REF)/api.h $(REF)/crypto_aead.h

all: $(BINARY).bin $(BINARY).list

%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) $(ARCH_FLAGS) -c $< -o $@

$(BINARY).elf: $(OBJS)
	$(CC) $(LDFLAGS) $(EX_DIR)/vector.o $(ARCH_FLAGS) $(OBJS) $(ELMO_DIR)/Examples/elmoasmfunctions.o $(LDLIBS) -o $@

$(BINARY).bin: $(BINARY).elf
	$(OBJCOPY) -Obinary $< $@

# Disassembly with source, used to map trace samples back to instructions.
$(BINARY).list: $(BINARY).elf
	$(OBJDUMP) -S $< > $@

# Native functional test of ref/ against the KAT file (no ELMO, hooks compiled out).
kat: kat_test.c $(REF)/encrypt.c $(REF)/spongent.c $(HDRS)
	gcc -O2 -I$(REF) kat_test.c $(REF)/encrypt.c $(REF)/spongent.c -o kat_test
	./kat_test $(REF)/LWC_AEAD_KAT_128_96.txt

clean:
	rm -f $(OBJS) $(BINARY).elf $(BINARY).bin $(BINARY).list $(BINARY).map kat_test

.PHONY: all clean kat
